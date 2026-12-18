# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Download a public model, build the ArcHitecture pack and write config/architec.json.

Standard library only. Five models are supported (--list-models): ud-iq4-xs, iq3-s (default), gyro-m,
qwen4-35b-a3b (ArcHitecture-F) and qwen4-35b-a3b-iq4-xs (ArcHitecture-Small, 32 GB UMA).
Layout under --root (default: the repository root), iq3-s shown (other models use per-model subfolders):
  data/models/<shard1>.gguf, <shard2>.gguf, mmproj-...-BF16.gguf, mmproj-...-Q8_0.gguf (mmproj is shared)
  data/packs/iq3_s/            (tools/build_pack.py output)
  data/expert-profile.bin      (initial STRP profile)
  config/architec.json

Options: --model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b}, --list-models, --check-only (diagnose and exit), --skip-download,
--no-vision, --write-config-only, --vram-budget-mib N (adds --vram-budget-mib to the generated engine args),
--root DIR, --hf-token TOKEN (or the HF_TOKEN environment variable).
"""
import argparse
import json
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request

HF_REPO = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
SHARD1_REL = "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
SHARD2_REL = "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
MMPROJ_REL = "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
SIZES = {SHARD1_REL: 54817524224, SHARD2_REL: 28800138432, MMPROJ_REL: 907543008}
MMPROJ_Q8_NAME = "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"
GIB = 1 << 30

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MODEL = "iq3-s"
# Shared vision weights live in data/models/ for the Qwen3.8 models (downloaded once); a spec may carry its own mmproj_*.
MODEL_CATALOG = {
    "ud-iq4-xs": {
        "title": "Qwen3.8-Flash-Next UD-IQ4_XS (Unsloth, highest quality)",
        "repo": "unsloth/Qwen3.8-Flash-Next-GGUF",
        "shards": [
            ("UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf", 10946618),
            ("UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf", 49604491008),
            ("UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf", 15256783680),
            ("UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf", 28800138432),
        ],
        "native": 0, "ple": 3,
        "models_subdir": "ud_iq4_xs",
        "pack": "ud_iq4_xs",
        "profile": "expert-profile-ud-iq4-xs.bin",
        "profile_save": "expert_profile_ud_iq4_xs_learned.bin",
        "conversation_save": "conversations-ud-iq4-xs",
        "model_name": "architec-ud-iq4-xs",
        "max_context": 262144,
        "extra_args": [],
        "pack_estimate": 62 * GIB,
        "ram_gib": 64,
        "vram_gib": 32,
        "note": "highest quality",
        "n_layers": 48, "n_expert": 512,
        "engine_family": "qwen3.8-flash-next",
        "cvec_family": "qwen38-2560d", "cvec_dim": 2560, "cvec_layers": [4, 44],
    },
    "iq3-s": {
        "title": "Qwen3.8-Flash-Next GSQ-RCO IQ3_S (fast & compact, default)",
        "repo": HF_REPO,
        "shards": [(SHARD1_REL, SIZES[SHARD1_REL]), (SHARD2_REL, SIZES[SHARD2_REL])],
        "native": 0, "ple": 1,
        "models_subdir": "",
        "pack": "iq3_s",
        "profile": "expert-profile.bin",
        "profile_save": "expert_profile_learned.bin",
        "conversation_save": "conversations",
        "model_name": "architec-iq3-s",
        "max_context": 262144,
        "extra_args": [],
        "pack_estimate": SIZES[SHARD1_REL] + SIZES[SHARD2_REL],
        "ram_gib": 64,
        "vram_gib": 32,
        "note": "fast & compact",
        "n_layers": 48, "n_expert": 512,
        "engine_family": "qwen3.8-flash-next",
        "cvec_family": "qwen38-2560d", "cvec_dim": 2560, "cvec_layers": [4, 44],
    },
    "gyro-m": {
        "title": "Qwen3.8-Flash-Next Gyro-M TQ2_0 (ArcHitecture-L, 32 GB)",
        "repo": "agentionai/Qwen3.8-Flash-Next-Gyro-GGUF",
        "shards": [("Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf", 91965774272)],
        "native": 0, "ple": 0,
        "models_subdir": "gyro_m_tq2_0",
        "pack": "gyro_m_tq2_0",
        "profile": "expert-profile-gyro-m.bin",
        "profile_save": "expert_profile_gyro_m_learned.bin",
        "conversation_save": "conversations-gyro-m",
        "model_name": "architec-gyro-m",
        "max_context": 131072,
        "extra_args": ["--conversation-cache-mib", "512"],
        "pack_estimate": 34 * GIB,
        "ram_gib": 32,
        "vram_gib": 32,
        "note": "32 GB RAM",
        "n_layers": 48, "n_expert": 512,
        "engine_family": "qwen3.8-flash-next",
        "cvec_family": "qwen38-2560d", "cvec_dim": 2560, "cvec_layers": [4, 44],
    },
    "qwen4-35b-a3b": {
        "title": "Qwen4-35B-A3B UD-Q4_K_XL + engram-Q8_0 (ArcHitecture-F, 32 GB RAM / 10 GB VRAM)",
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "shards": [
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144),
            ("engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file", 21760487616),
        ],
        "native": 0, "ple": 1,
        # only the model shard feeds build_pack: the engram file is the standalone PLE table (shard 2 of UD-Q4_K_XL is not used)
        "pack_shards": [0],
        "models_subdir": "qwen4_35b_a3b_ud_q4_k_xl",
        "pack": "qwen4_35b_a3b_ud_q4_k_xl",
        "profile": "expert-profile-qwen4-35b-a3b.bin",
        "profile_save": "expert_profile_qwen4_35b_a3b_learned.bin",
        "conversation_save": "conversations-qwen4-35b-a3b",
        "model_name": "architec-qwen4-35b-a3b",
        "max_context": 65536,
        "extra_args": ["--conversation-cache-mib", "512"],
        "pack_estimate": 23 * GIB,
        "ram_gib": 32,
        "vram_gib": 10,
        "note": "ArcHitecture-F",
        # body layers blk.0..blk.39 (block_count 41 - nextn_predict_layers 1; the MTP layer blk.40 is not packed)
        "n_layers": 40, "n_expert": 256,
        "engine_family": "qwen4-35b-a3b",
        "cvec_family": "qwen4-2048d", "cvec_dim": 2048, "cvec_layers": [4, 36],
        # model-specific vision weights, stored inside the model's own folder (never collides with the shared mmproj)
        "mmproj_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "mmproj_rel": "mmproj-BF16.gguf",
        "mmproj_size": 902822144,
        "mmproj_q8_name": "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        # optional Adaptive Looped sidecar (24 MB, Apache-2.0); stored next to the model shards, off unless --loop-adapter
        "loop_adapter_repo": "rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B",
        "loop_adapter_files": [
            ("loop_sidecar.safetensors", 24908232),
            ("loop_sidecar.json", 763),
        ],
    },
    "qwen4-35b-a3b-iq4-xs": {
        "title": "Qwen4-35B-A3B UD-IQ4_XS + embedded engram-IQ4_NL (ArcHitecture-Small, 32 GB UMA)",
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "shards": [
            ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464),
            ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240),
        ],
        "native": 0, "ple": 1,
        # shard 1 holds body weights (blk.0..blk.39 + embedded blk.40 MTP); shard 2 holds the embedded engram-IQ4_NL PLE table
        "pack_shards": [0],
        "models_subdir": "qwen4_35b_a3b_ud_iq4_xs",
        "pack": "qwen4_35b_a3b_ud_iq4_xs",
        "profile": "expert-profile-qwen4-35b-a3b.bin",
        "profile_save": "expert_profile_qwen4_35b_a3b_iq4_xs_learned.bin",
        "conversation_save": "conversations-qwen4-35b-a3b-iq4-xs",
        "model_name": "architec-qwen4-35b-a3b-small",
        "max_context": 32768,
        "extra_args": ["--conversation-cache-mib", "512"],
        "pack_estimate": 18 * GIB,
        "ram_gib": 32,
        "vram_gib": 16,
        "note": "ArcHitecture-Small",
        "n_layers": 40, "n_expert": 256,
        "engine_family": "qwen4-35b-a3b",
        "cvec_family": "qwen4-2048d", "cvec_dim": 2048, "cvec_layers": [4, 36],
        "mmproj_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "mmproj_rel": "mmproj-BF16.gguf",
        "mmproj_size": 902822144,
        "mmproj_q8_name": "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "loop_adapter_repo": "rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B",
        "loop_adapter_files": [
            ("loop_sidecar.safetensors", 24908232),
            ("loop_sidecar.json", 763),
        ],
    },
    "m5-nano": {
        "title": "Mistral 5 Nano Preview MXFP4 (ArcHitecture-M5, 64 GB RAM [13-26 GB used] / 32 GB VRAM, text-only)",
        "repo": "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        "shards": [("NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", 59897383776)],
        "shard_sha256": {
            "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf": "52fdf74c8b99e85edf99ba063331668c2001119cc6b1c3d505ac723499928115",
        },
        "native": 0, "ple": 0,
        "models_subdir": "nemochonk_mxfp4",
        "pack": "nemochonk_mxfp4",
        "profile": "m5-expert-profile-factory.json",
        "profile_save": "",
        "conversation_save": "",
        "model_name": "architec-m5-nemochonk",
        "max_context": 32768,
        "extra_args": [
            "--trunk-precision", "fp8",
            "--vram-min-free-mib", "1250",
            "--prefill-chunk", "512",
            "--max-think-frac", "0.75",
        ],
        "pack_estimate": 46 * GIB,
        "ram_gib": 64,
        "vram_gib": 32,
        "note": "ArcHitecture-M5 (text-only)",
        "license": "Mistral 5 Ecosystem Open-Weight License (commercial use permitted; separate license required if annual revenue > $1B or offering MaaS)",
        "n_layers": 40, "n_expert": 512,
        "engine_family": "mistral5",
        "direct_gguf": True,
        "vision_supported": False,
        "cvec_family": "m5-3072d", "cvec_dim": 3072, "cvec_layers": [4, 35],
    },
}

MODEL_ALIASES = {
    "ud-iq4-xs": "ud-iq4-xs", "ud_iq4_xs": "ud-iq4-xs", "ud4xs": "ud-iq4-xs",
    "iq3-s": "iq3-s", "iq3_s": "iq3-s", "gsq-rco-iq3-s": "iq3-s", "gsq_rco_iq3_s": "iq3-s",
    "gyro-m": "gyro-m", "gyro_m": "gyro-m", "gyro-m-tq2-0": "gyro-m", "gyro_m_tq2_0": "gyro-m",
    "qwen4-35b-a3b": "qwen4-35b-a3b", "qwen4_35b_a3b": "qwen4-35b-a3b", "qwen4": "qwen4-35b-a3b",
    "archi-f": "qwen4-35b-a3b", "flash": "qwen4-35b-a3b",
    "ud-q4-k-xl": "qwen4-35b-a3b", "ud_q4_k_xl": "qwen4-35b-a3b", "qwen4-q4kxl": "qwen4-35b-a3b",
    "qwen4-35b-a3b-iq4-xs": "qwen4-35b-a3b-iq4-xs",
    "qwen4_35b_a3b_iq4_xs": "qwen4-35b-a3b-iq4-xs",
    "qwen4-iq4-xs": "qwen4-35b-a3b-iq4-xs",
    "qwen4-small": "qwen4-35b-a3b-iq4-xs",
    "archi-small": "qwen4-35b-a3b-iq4-xs",
    "archi-s": "qwen4-35b-a3b-iq4-xs",
    "m5-nano": "m5-nano", "m5": "m5-nano", "architec-m5": "m5-nano", "architecture-m5": "m5-nano",
    "archi-m5": "m5-nano", "mistral5": "m5-nano", "mistral-5": "m5-nano", "mistral-5-nano": "m5-nano",
    "nemochonk": "m5-nano", "nemochonk-mxfp4": "m5-nano",
    "auto": "auto",
}
AUTO_RAM_THRESHOLD_GIB = 40.0
AUTO_VRAM_Q4_THRESHOLD_GIB = 28.0

# Wave 5a: Intel Arc B / Arc Pro B full lineup virtual presets (10 / 12 / 16 / 24 / 32 GB)
GPU_PRESETS = {
    "b570-10gb": {
        "title": "Intel Arc B570 (10 GB VRAM)",
        "vram_gib": 10,
        "vram_budget_mib": 9728,
        "q4_max_context": 65536,
        "q4_batch": "0",
        "q4_mtp": "auto",
        "q4_ple_io": "direct",
        "recommended_model": "qwen4-35b-a3b",
    },
    "b580-12gb": {
        "title": "Intel Arc B580 (12 GB VRAM)",
        "vram_gib": 12,
        "vram_budget_mib": 11520,
        "q4_max_context": 65536,
        "q4_batch": "0",
        "q4_mtp": "auto",
        "q4_ple_io": "direct",
        "recommended_model": "qwen4-35b-a3b",
    },
    "pro-b50-16gb": {
        "title": "Intel Arc Pro B50 (16 GB VRAM)",
        "vram_gib": 16,
        "vram_budget_mib": 15360,
        "q4_max_context": 65536,
        "q4_batch": "0",
        "q4_mtp": "auto",
        "q4_ple_io": "direct",
        "recommended_model": "qwen4-35b-a3b",
    },
    "pro-b60-24gb": {
        "title": "Intel Arc Pro B60 (24 GB VRAM)",
        "vram_gib": 24,
        "vram_budget_mib": 23552,
        "q4_max_context": 65536,
        "q4_batch": "0",
        "q4_mtp": "auto",
        "q4_ple_io": "direct",
        "recommended_model": "qwen4-35b-a3b",
    },
    "pro-b65-32gb": {
        "title": "Intel Arc Pro B65 (32 GB VRAM, virtual-compatible)",
        "vram_gib": 32,
        "vram_budget_mib": None,
        "q4_max_context": 65536,
        "q4_batch": "auto",
        "q4_mtp": "auto",
        "q4_ple_io": "direct",
        "recommended_model": "ud-iq4-xs",
    },
    "pro-b70-32gb": {
        "title": "Intel Arc Pro B70 (32 GB VRAM, verified reference)",
        "vram_gib": 32,
        "vram_budget_mib": None,
        "q4_max_context": 65536,
        "q4_batch": "auto",
        "q4_mtp": "auto",
        "q4_ple_io": "direct",
        "recommended_model": "ud-iq4-xs",
    },
    "arc-140v-uma-32gb": {
        "title": "Intel Arc 140V (Core Ultra 200V / 32 GB UMA, ArcHitecture-Small)",
        "vram_gib": 16,
        "vram_budget_mib": None,
        "q4_max_context": 32768,
        "q4_max_supported_context": 65536,
        "q4_batch": "0",
        "q4_mtp": "auto",
        "q4_ple_io": "direct",
        "q4_pcie_frac": "1.00",
        "q4_spec": "4",
        "uma_igpu": True,
        "recommended_model": "qwen4-35b-a3b-iq4-xs",
    },
    "arc-140v-uma-32gb-64k": {
        "title": "Intel Arc 140V (Core Ultra 200V / 32 GB UMA, 64K Long-Context)",
        "vram_gib": 16,
        "vram_budget_mib": None,
        "q4_max_context": 65536,
        "q4_max_supported_context": 65536,
        "q4_batch": "0",
        "q4_mtp": "auto",
        "q4_ple_io": "direct",
        "q4_pcie_frac": "1.00",
        "q4_spec": "4",
        "uma_igpu": True,
        "recommended_model": "qwen4-35b-a3b-iq4-xs",
    },
}

GPU_PRESET_ALIASES = {
    "b570-10gb": "b570-10gb", "b570": "b570-10gb", "10gb": "b570-10gb",
    "b580-12gb": "b580-12gb", "b580": "b580-12gb", "12gb": "b580-12gb",
    "pro-b50-16gb": "pro-b50-16gb", "pro-b50": "pro-b50-16gb", "b50": "pro-b50-16gb", "16gb": "pro-b50-16gb",
    "pro-b60-24gb": "pro-b60-24gb", "pro-b60": "pro-b60-24gb", "b60": "pro-b60-24gb", "24gb": "pro-b60-24gb",
    "pro-b65-32gb": "pro-b65-32gb", "pro-b65": "pro-b65-32gb", "b65": "pro-b65-32gb",
    "pro-b70-32gb": "pro-b70-32gb", "pro-b70": "pro-b70-32gb", "b70": "pro-b70-32gb", "32gb": "pro-b70-32gb",
    "arc-140v-uma-32gb": "arc-140v-uma-32gb", "arc-140v": "arc-140v-uma-32gb", "140v": "arc-140v-uma-32gb",
    "258v": "arc-140v-uma-32gb", "core-ultra-200v": "arc-140v-uma-32gb", "uma-32gb": "arc-140v-uma-32gb",
    "small": "arc-140v-uma-32gb",
    "arc-140v-uma-32gb-64k": "arc-140v-uma-32gb-64k", "arc-140v-64k": "arc-140v-uma-32gb-64k",
    "140v-64k": "arc-140v-uma-32gb-64k", "258v-64k": "arc-140v-uma-32gb-64k",
    "core-ultra-200v-64k": "arc-140v-uma-32gb-64k", "uma-32gb-64k": "arc-140v-uma-32gb-64k",
    "small-64k": "arc-140v-uma-32gb-64k", "uma-64k": "arc-140v-uma-32gb-64k",
}


def normalize_gpu_preset(name):
    """Canonical Intel Arc B / Arc Pro B GPU preset id, or raise ValueError."""
    key = str(name).strip().lower()
    if key not in GPU_PRESET_ALIASES:
        raise ValueError("unknown gpu preset %r (choose from: %s)" % (name, ", ".join(GPU_PRESETS)))
    return GPU_PRESET_ALIASES[key]


def list_gpu_presets(out=print):
    out("%-14s %-6s %-10s %-8s %-6s %s" % ("preset", "VRAM", "budget", "Q4 batch", "Q4 MTP", "description"))
    for pid, g in GPU_PRESETS.items():
        bstr = ("%d MiB" % g["vram_budget_mib"]) if g["vram_budget_mib"] else "unlimited"
        out("%-14s %-6s %-10s %-8s %-6s %s" % (
            pid, "%d GB" % g["vram_gib"], bstr, g["q4_batch"], g["q4_mtp"], g["title"]))


def normalize_model_id(name):
    """Canonical model id ('ud-iq4-xs' | 'iq3-s' | 'gyro-m' | 'qwen4-35b-a3b' | 'auto') from a name or alias; ValueError otherwise."""
    key = str(name).strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError("unknown model %r (choose from: %s)" % (name, ", ".join(["auto"] + list(MODEL_CATALOG))))
    return MODEL_ALIASES[key]


def detect_total_ram_gib():
    """Total physical RAM in GiB (stdlib only), or None when it cannot be detected."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return st.ullTotalPhys / GIB
        with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / GIB
    except Exception:
        return None
    return None


def resolve_auto_model(ram_gib=None, vram_gib=None, gpu_preset=None):
    """'auto' choice: uma_igpu preset -> its recommended_model; VRAM < 28 GiB -> qwen4-35b-a3b; <= 40 GiB RAM -> gyro-m; else -> ud-iq4-xs."""
    if gpu_preset:
        gp = GPU_PRESETS[normalize_gpu_preset(gpu_preset)]
        if gp.get("uma_igpu"):
            return gp["recommended_model"]
        if vram_gib is None:
            vram_gib = gp["vram_gib"]
    if vram_gib is not None and vram_gib < AUTO_VRAM_Q4_THRESHOLD_GIB:
        return "qwen4-35b-a3b"
    if ram_gib is not None and ram_gib <= AUTO_RAM_THRESHOLD_GIB:
        return "gyro-m"
    return "ud-iq4-xs"


def _spec(model):
    return MODEL_CATALOG[normalize_model_id_strict(model)]


def normalize_model_id_strict(model, vram_gib=None, gpu_preset=None):
    if model is None:
        if gpu_preset:
            return GPU_PRESETS[normalize_gpu_preset(gpu_preset)]["recommended_model"]
        model = DEFAULT_MODEL
    m = normalize_model_id(model)
    if m == "auto":
        m = resolve_auto_model(detect_total_ram_gib(), vram_gib=vram_gib, gpu_preset=gpu_preset)
    return m


def list_models(out=print):
    ram = detect_total_ram_gib()
    rec = resolve_auto_model(ram)
    out("%-14s %-8s %-9s %-7s %-10s %s" % ("model", "RAM", "context", "shards", "download", "description"))
    for mid, m in MODEL_CATALOG.items():
        dl = sum(sz for _, sz in m["shards"])
        out("%-14s %-8s %-9d %-7d %-10s %s%s%s" % (
            mid, "%d GB" % m["ram_gib"], m["max_context"], len(m["shards"]), "%.1f GiB" % (dl / GIB), m["title"],
            "  [default]" if mid == DEFAULT_MODEL else "",
            "  [preview: download only]" if m.get("download_only_preview") else ""))
    out("shared vision mmproj: %.2f GiB (downloaded once, reused by the Qwen3.8 models; qwen4-35b-a3b keeps its own)"
        % (SIZES[MMPROJ_REL] / GIB))
    out("auto on this host (%s RAM): %s" % ("%.1f GiB" % ram if ram is not None else "unknown", rec))


def _base(rel):
    return rel.rsplit("/", 1)[-1]


def mmproj_info(spec):
    """(repo, rel_path_in_repo, size_bytes, q8_file_name, own_dir) of the vision weights for a catalog spec."""
    if "mmproj_rel" in spec:
        return spec["mmproj_repo"], spec["mmproj_rel"], spec["mmproj_size"], spec["mmproj_q8_name"], True
    return HF_REPO, MMPROJ_REL, SIZES[MMPROJ_REL], MMPROJ_Q8_NAME, False


def paths(root, model=DEFAULT_MODEL):
    spec = _spec(model)
    mid = normalize_model_id_strict(model)
    shared = os.path.join(root, "data", "models")  # mmproj is shared by all models
    m = os.path.join(shared, spec["models_subdir"]) if spec["models_subdir"] else shared
    shards = [os.path.join(m, _base(rel)) for rel, _ in spec["shards"]]
    _, mm_rel, _, mm_q8, mm_own = mmproj_info(spec)
    mm_dir = m if mm_own else shared
    p = {
        "model": mid,
        "models": m,
        "mmproj_bf16": os.path.join(mm_dir, _base(mm_rel)),
        "mmproj_q8": os.path.join(mm_dir, mm_q8),
        "pack": os.path.join(root, "data", "packs", spec["pack"]),
        "profile": os.path.join(root, "data", spec["profile"]),
        "config": os.path.join(root, "config", "architec.json"),
        "shards": shards,
        "native_shard": shards[spec["native"]],
        "ple_shard": shards[spec["ple"]],
    }
    for i, sp in enumerate(shards, 1):
        p["shard%d" % i] = sp
    if "loop_adapter_repo" in spec:
        p["loop_adapter"] = os.path.join(m, "loop_sidecar.safetensors")
        p["loop_adapter_json"] = os.path.join(m, "loop_sidecar.json")
    return p


# ---------------------------------------------------------------- download
def _stdout_isatty():
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def download(url, dest, expected, token=None, log=print):
    """Resumable download to dest (.part file, Range requests). Skips when dest already has the expected size."""
    if os.path.isfile(dest) and os.path.getsize(dest) == expected:
        log("skip (already complete): %s" % os.path.basename(dest))
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    pos = os.path.getsize(part) if os.path.isfile(part) else 0
    if pos > expected:
        os.remove(part)
        pos = 0
    while pos < expected:
        req = urllib.request.Request(url)
        if pos:
            req.add_header("Range", "bytes=%d-" % pos)
        if token:
            req.add_header("Authorization", "Bearer " + token)
        try:
            resp = urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code == 416:
                break
            raise
        if pos and getattr(resp, "status", 206) != 206:  # server ignored Range: restart
            pos = 0
        last = time.time()
        start = time.time()
        got0 = pos
        name = os.path.basename(dest)
        tty = _stdout_isatty()

        def progress(rate):
            # "[DL 42%] name 1.0/2.0 GiB 10.0 MB/s": one line per second; '\r' only on a real terminal so that
            # pipe readers (GUI launcher) get plain, flushed lines.
            msg = "[DL %.0f%%] %s %.1f/%.1f GiB %.1f MB/s" % (100.0 * pos / expected, name, pos / GIB, expected / GIB, rate)
            log(("\r" + msg) if tty else msg)
            try:
                sys.stdout.flush()
            except Exception:
                pass

        progress(0.0)
        with resp, open(part, "ab" if pos else "wb") as out:
            while True:
                b = resp.read(1 << 20)
                if not b:
                    break
                out.write(b)
                pos += len(b)
                now = time.time()
                if now - last >= 1.0:
                    progress((pos - got0) / max(now - start, 1e-6) / 1e6)
                    last = now
        if pos < expected:
            log("connection ended at %d of %d bytes; retrying" % (pos, expected))
            time.sleep(2)
    if os.path.getsize(part) != expected:
        raise RuntimeError("%s: size %d != expected %d" % (dest, os.path.getsize(part), expected))
    os.replace(part, dest)
    log("[DL 100%%] done: %s" % os.path.basename(dest))


def _present(path, size):
    return os.path.isfile(path) and os.path.getsize(path) == size


def _loop_items(spec, p):
    """[(key, path, size)] of the optional Adaptive Looped sidecar files ([] when the model has none)."""
    if "loop_adapter_files" not in spec:
        return []
    out = []
    for name, size in spec["loop_adapter_files"]:
        key = "loop_adapter" if name.endswith(".safetensors") else "loop_adapter_json"
        out.append((key, p[key], size))
    return out


def status(root, vision=True, model=DEFAULT_MODEL, *, loop_adapter=False):
    spec = _spec(model)
    p = paths(root, model)
    items = [("shard%d" % i, p["shards"][i - 1], size) for i, (_, size) in enumerate(spec["shards"], 1)]
    if vision and spec.get("vision_supported", True):
        items.append(("mmproj_bf16", p["mmproj_bf16"], mmproj_info(spec)[2]))
    if loop_adapter:
        items += _loop_items(spec, p)
    missing = [(k, path, size) for k, path, size in items if not _present(path, size)]
    return p, items, missing


def space_report(root, missing, vision=True, model=DEFAULT_MODEL, *, loop_adapter=False):
    """(free_bytes, download_bytes, total_needed_bytes) for the missing downloads plus the pack expansion."""
    probe = root
    while not os.path.isdir(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free
    if loop_adapter:  # make sure the sidecar files are counted even if `missing` came from status(loop_adapter=False)
        known = {path for _, path, _ in missing}
        missing = list(missing) + [(k, path, size) for k, path, size in _loop_items(_spec(model), paths(root, model))
                                   if path not in known and not _present(path, size)]
    dl = sum(s for _, path, s in missing) - sum(
        os.path.getsize(path + ".part") for _, path, s in missing if os.path.isfile(path + ".part"))
    pack = _spec(model)["pack_estimate"]  # experts.bin ~ the expert tensors of the shards (upper bound)
    q8 = (mmproj_info(_spec(model))[2] // 2) if (vision and _spec(model).get("vision_supported", True)) else 0
    return free, max(dl, 0), max(dl, 0) + pack + q8


MAX_CVEC_GGUF_BYTES = 128 * 1024 * 1024


def cvec_dir(root):
    return os.path.join(root, "models", "control_vectors")


def inspect_cvec_gguf_header(path):
    """Zero-dependency GGUF v2/v3 header validator for Control Vector files (stdlib only)."""
    res = {"ok": False, "error": "", "architecture": "", "n_directions": 0, "min_layer": -1, "max_layer": -1, "dim": 0}
    try:
        if not os.path.isfile(path):
            res["error"] = "control vector file not found: %s" % path
            return res
        sz = os.path.getsize(path)
        if sz <= 0 or sz >= MAX_CVEC_GGUF_BYTES:
            res["error"] = "control vector file size out of range (%d bytes)" % sz
            return res
        with open(path, "rb") as f:
            def rd_exact(n):
                b = f.read(n)
                if len(b) != n:
                    raise EOFError("unexpected EOF in GGUF header")
                return b

            def rd_u32():
                return struct.unpack("<I", rd_exact(4))[0]

            def rd_u64():
                return struct.unpack("<Q", rd_exact(8))[0]

            def rd_str():
                ln = rd_u64()
                if ln > 64 * 1024 * 1024:
                    raise ValueError("GGUF string too large")
                return rd_exact(ln).decode("utf-8", errors="strict") if ln else ""

            def skip_val(vt, depth=0):
                if depth > 4:
                    raise ValueError("GGUF array nesting too deep")
                if vt in (0, 1, 7):
                    f.seek(1, os.SEEK_CUR)
                elif vt in (2, 3):
                    f.seek(2, os.SEEK_CUR)
                elif vt in (4, 5, 6):
                    f.seek(4, os.SEEK_CUR)
                elif vt in (10, 11, 12):
                    f.seek(8, os.SEEK_CUR)
                elif vt == 8:
                    ln = rd_u64()
                    if ln > 64 * 1024 * 1024:
                        raise ValueError("GGUF string value too large")
                    f.seek(ln, os.SEEK_CUR)
                elif vt == 9:
                    et, cnt = rd_u32(), rd_u64()
                    if cnt > 1000000:
                        raise ValueError("GGUF array too large")
                    for _ in range(cnt):
                        skip_val(et, depth + 1)
                else:
                    raise ValueError("unsupported GGUF metadata type %d" % vt)

            if rd_exact(4) != b"GGUF":
                res["error"] = "not a valid GGUF file (bad magic)"
                return res
            ver = rd_u32()
            if ver not in (2, 3):
                res["error"] = "unsupported GGUF version v%d" % ver
                return res
            n_tensors, n_kv = rd_u64(), rd_u64()
            if n_tensors > 16384 or n_kv > 16384:
                res["error"] = "GGUF header counts exceed control vector bounds"
                return res
            for _ in range(n_kv):
                k, vt = rd_str(), rd_u32()
                if k == "general.architecture" and vt == 8:
                    res["architecture"] = rd_str()
                else:
                    skip_val(vt, 0)
            if res["architecture"] and res["architecture"].lower() != "controlvector":
                res["error"] = "not a controlvector GGUF (general.architecture=%s)" % res["architecture"]
                return res
            for _ in range(n_tensors):
                name, n_dims = rd_str(), rd_u32()
                if n_dims == 0 or n_dims > 4:
                    res["error"] = "invalid tensor rank %d for %s" % (n_dims, name)
                    return res
                ne = [rd_u64() for _ in range(n_dims)]
                rd_u32()
                rd_u64()
                if name.startswith("direction."):
                    suf = name[len("direction."):]
                    if not suf or not suf.isascii() or not suf.isdigit():
                        res["error"] = "direction.<layer> suffix must be decimal integer: %s" % name
                        return res
                    layer = int(suf)
                    if layer > 10000:
                        res["error"] = "direction.<layer> index out of range: %s" % name
                        return res
                    if n_dims != 1 or ne[0] == 0:
                        res["error"] = "%s must be a 1D vector (got %dD)" % (name, n_dims)
                        return res
                    if res["dim"] == 0:
                        res["dim"] = int(ne[0])
                    elif res["dim"] != int(ne[0]):
                        res["error"] = "inconsistent direction dim (%d vs %d in %s)" % (res["dim"], ne[0], name)
                        return res
                    if res["n_directions"] == 0 or layer < res["min_layer"]:
                        res["min_layer"] = layer
                    if res["n_directions"] == 0 or layer > res["max_layer"]:
                        res["max_layer"] = layer
                    res["n_directions"] += 1
            if res["n_directions"] == 0:
                res["error"] = "GGUF contains no direction.<layer> tensors"
                return res
            res["ok"] = True
            return res
    except Exception as e:
        res["error"] = str(e)
        return res


def find_matching_cvec(root, model=DEFAULT_MODEL):
    """Find a local Control Vector .gguf matching the model's cvec_dim and cvec_layers, or '' if none."""
    spec = _spec(model)
    p = paths(root, model)
    exp_dim = spec["cvec_dim"]
    n_layers = spec["n_layers"]
    lo, hi = spec["cvec_layers"]

    def _ok(cand):
        if not os.path.isfile(cand) or not cand.lower().endswith(".gguf"):
            return False
        insp = inspect_cvec_gguf_header(cand)
        if not insp["ok"] or insp["dim"] != exp_dim:
            return False
        if insp["min_layer"] >= n_layers or insp["max_layer"] < lo or insp["min_layer"] > hi:
            return False
        return True

    direct = os.path.join(p["pack"], "control_vector.gguf")
    if _ok(direct):
        return direct
    for d in (
        os.path.join(root, "models", "control_vectors"),
        os.path.join(root, "models", "abliteration"),
        os.path.join(root, "data", "control_vectors"),
        os.path.join(root, "data", "abliteration"),
        os.path.join(root, "data", "models", "control_vectors"),
    ):
        if not os.path.isdir(d):
            continue
        matches = sorted(os.path.join(d, fn) for fn in os.listdir(d) if _ok(os.path.join(d, fn)))
        if matches:
            return matches[0]
    return ""


def import_cvec_for_model(root, model, source, token=None, log=print):
    """Validate (2560d vs 2048d & layer bounds) and import a Control Vector .gguf from local path or https:// URL."""
    spec = _spec(model)
    src = str(source or "").strip()
    if not src:
        raise ValueError("--cvec-from requires a non-empty local .gguf path or https:// URL")
    dest_dir = cvec_dir(root)
    os.makedirs(dest_dir, exist_ok=True)

    is_https = src.lower().startswith("https://")
    if "://" in src and not is_https:
        raise ValueError("--cvec-from only accepts local file paths or https:// URLs (got %r)" % src)

    raw_base = os.path.basename(src.split("?", 1)[0].rstrip("/")) or ("%s.gguf" % spec["cvec_family"])
    if not raw_base.lower().endswith(".gguf"):
        raw_base += ".gguf"
    dest = os.path.join(dest_dir, raw_base)
    part = dest + ".part"
    try:
        if is_https:
            req = urllib.request.Request(src)
            if token:
                req.add_header("Authorization", "Bearer " + token)
            total = 0
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total >= MAX_CVEC_GGUF_BYTES:
                        raise ValueError("control vector download exceeds 128 MiB limit")
                    out.write(chunk)
        else:
            if not os.path.isfile(src):
                raise ValueError("control vector file not found: %s" % src)
            if os.path.getsize(src) >= MAX_CVEC_GGUF_BYTES:
                raise ValueError("control vector file exceeds 128 MiB limit: %s" % src)
            shutil.copyfile(src, part)

        insp = inspect_cvec_gguf_header(part)
        if not insp["ok"]:
            raise ValueError("invalid control vector GGUF: %s" % insp["error"])
        if insp["dim"] != spec["cvec_dim"]:
            raise ValueError(
                "control vector dimension mismatch for %s: expected 1D [%d], got 1D [%d]"
                % (normalize_model_id_strict(model), spec["cvec_dim"], insp["dim"])
            )
        lo, hi = spec["cvec_layers"]
        if insp["min_layer"] >= spec["n_layers"] or insp["max_layer"] < lo or insp["min_layer"] > hi:
            raise ValueError(
                "control vector layer range [%d..%d] does not overlap %s preset [%d..%d]"
                % (insp["min_layer"], insp["max_layer"], normalize_model_id_strict(model), lo, hi)
            )
        os.replace(part, dest)
        log("imported control vector: %s (%dd, %d directions, L%d..%d)" % (
            os.path.basename(dest), insp["dim"], insp["n_directions"], insp["min_layer"], insp["max_layer"]))
        return dest
    except Exception:
        if os.path.isfile(part):
            try:
                os.remove(part)
            except OSError:
                pass
        raise


# ---------------------------------------------------------------- config
def find_engine(root):
    for rel in ("bin/architec.exe", "build/architec.exe"):
        if os.path.isfile(os.path.join(root, rel)):
            return rel
    return "build/architec.exe"


def find_vision_engine(root):
    for rel in ("bin/architec-vision.exe", "build/architec-vision.exe"):
        if os.path.isfile(os.path.join(root, rel)):
            return rel
    return "build/architec-vision.exe"


def find_q4_engine(root):
    """Dedicated derived engine for the qwen4-35b-a3b (ArcHitecture-F) family (Wave 3b)."""
    for rel in ("bin/architec-q4.exe", "build/architec-q4.exe"):
        if os.path.isfile(os.path.join(root, rel)):
            return rel
    return "build/architec-q4.exe"


def find_m5_engine(root):
    """Dedicated standalone MIT engine for Mistral 5 Nano (ArcHitecture-M5)."""
    for rel in ("bin/architec-m5.exe", "build/architec-m5.exe"):
        if os.path.isfile(os.path.join(root, rel)):
            return rel
    return "build/architec-m5.exe"


def make_config(root, vision=True, model=DEFAULT_MODEL, vram_budget_mib=None, gpu_preset=None, *, loop_adapter=False, draft_vocab=None, max_context=None, ephemeral=False):
    rel = lambda p: os.path.relpath(p, root).replace(os.sep, "/")
    gp = GPU_PRESETS[normalize_gpu_preset(gpu_preset)] if gpu_preset else None
    mid = normalize_model_id_strict(model, vram_gib=(gp["vram_gib"] if gp else None), gpu_preset=gpu_preset)
    spec = MODEL_CATALOG[mid]
    p = paths(root, mid)
    if spec["engine_family"] == "mistral5":
        max_ctx = int(max_context) if max_context is not None else spec["max_context"]
        if max_ctx < 1024:
            raise ValueError("--max-context must be >= 1024, got %r" % (max_context,))
        args = [
            "--model", rel(p["native_shard"]),
            "--max-context", str(max_ctx),
            "--trunk-precision", "fp8",
            "--vram-min-free-mib", "1250",
            "--prefill-chunk", "512",
            "--max-think-frac", "0.75",
            "--expert-profile", "assets/m5-expert-profile-factory.json",
        ]
        # Auto-enable --pack-cache only when existing or disk has >= 110 GiB free (leaves >= 64 GiB headroom).
        pc_path = os.path.join(p["models"], "m5_v3_fastload.pack")
        try:
            probe = p["models"]
            while not os.path.isdir(probe) and os.path.dirname(probe) != probe:
                probe = os.path.dirname(probe)
            free_b = shutil.disk_usage(probe).free
            if os.path.isfile(pc_path) or free_b >= 110 * GIB:
                args.extend(["--pack-cache", rel(pc_path)])
        except OSError:
            pass
        cfg = {
            "exe": find_m5_engine(root),
            "cwd": ".",
            "protocol": "mistral5",
            "tokenizer": rel(p["models"]) + "/tokenizer",
            "model_name": spec["model_name"],
            "host": "127.0.0.1",
            "port": 8080,
            "keepwarm": 25,
            "prevent_sleep": False,
            "default_max_tokens": 4096,
            "default_temperature": 1.0,
            "max_think_frac": 0.75,
            "reasoning_budget_tokens": 0,
            "ready_timeout_s": 900,
            "log": None if ephemeral else "data/logs/architec-m5.log",
            "args": args,
            "env": {"ZES_ENABLE_SYSMAN": "1"},
            "lang_guard": {"enabled": False, "mode": "off"},
            "control_vector": {
                "enabled": False,
                "preset": "auto",
                "use_preset": True,
                "path": "",
                "mode": "project",
                "dir": "per-layer",
                "layers": list(spec["cvec_layers"]),
                "default_scale": 1.0,
            },
        }
        if ephemeral:
            cfg["ephemeral"] = True
        return cfg
    eff_budget = vram_budget_mib if vram_budget_mib else (gp["vram_budget_mib"] if gp else None)
    max_ctx = spec["max_context"]
    extra = list(spec["extra_args"])
    if gp and spec["engine_family"] == "qwen4-35b-a3b":
        max_ctx = gp["q4_max_context"]
        extra += ["--ple-io", gp["q4_ple_io"], "--mtp", gp["q4_mtp"], "--batch", gp["q4_batch"]]
    if max_context is not None:
        if int(max_context) < 1024:
            raise ValueError("--max-context must be >= 1024, got %r" % (max_context,))
        max_ctx = int(max_context)
    if ephemeral and spec["engine_family"] == "qwen4-35b-a3b":
        extra += ["--ephemeral"]
    if loop_adapter and "loop_adapter" in p:
        extra += ["--loop-adapter", rel(p["loop_adapter"]), "--loop-mode", "auto"]
    if draft_vocab and spec["engine_family"] == "qwen4-35b-a3b":
        dv_arg = draft_vocab if str(draft_vocab).lower() in ("off", "none", "0") else rel(os.path.abspath(draft_vocab))
        extra += ["--draft-vocab", dv_arg]
    pcie_val = gp.get("q4_pcie_frac", "0.00") if (gp and spec["engine_family"] == "qwen4-35b-a3b") else "0.00"
    if gp and spec["engine_family"] == "qwen4-35b-a3b" and "q4_spec" in gp:
        spec_val = str(gp["q4_spec"])
    else:
        spec_val = "5" if (gp and spec["engine_family"] == "qwen4-35b-a3b" and gp["q4_mtp"] != "off") else "4"
    cfg = {
        "exe": find_q4_engine(root) if spec["engine_family"] == "qwen4-35b-a3b" else find_engine(root),
        "cwd": ".",
        "tokenizer": rel(p["pack"]) + "/tokenizer",
        "model_name": spec["model_name"],
        "host": "127.0.0.1",
        "port": 8080,
        "keepwarm": 25,
        "prevent_sleep": False,
        "default_max_tokens": 4096,
        "reasoning_budget_tokens": 0,
        "ready_timeout_s": 900,
        "log": "data/logs/architec.log",
        "args": [
            "--pack", rel(p["pack"]),
            "--native", rel(p["native_shard"]),
            "--ple-gguf", rel(p["ple_shard"]),
            "--expert-profile", rel(p["profile"]),
            "--expert-cache", "auto",
            "--pcie-frac", pcie_val,
            "--prefill", "auto",
            "--spec", spec_val,
            "--max-context", str(max_ctx),
            "--kv", "int8",
        ] + extra + (["--vram-budget-mib", str(int(eff_budget))] if eff_budget else []),
        "env": {
            "ZES_ENABLE_SYSMAN": "1",
            "ARCHI_SKIP_DEVICE_TUNE": "1",
            "ARCHI_ARENA_NO_REGISTER": "1",
            "ARCHI_ARENA_LOW_RAM": "keep",
            "ARCHI_ARENA_LARGE_PAGES": "0",
            "ARCHI_ROUTE_PRIOR": "1.5",
            "ARCHI_KVA": "1",
            "ARCHI_SERVE_SKIP_CAPTURE": "2",
            "ARCHI_ROUTE_TOP10_SKIP": "1",
        },
        "expert_profile_save": "data/" + spec["profile_save"],
        "expert_profile_save_every": 600,
        "conversation_save": "data/" + spec["conversation_save"],
        "conversation_save_compress": True,
        "control_vector": {
            "enabled": False,
            "preset": "auto",
            "use_preset": True,
            "path": "",
            "mode": "project",
            "dir": "per-layer",
            "layers": list(spec["cvec_layers"]),
            "default_scale": 1.0,
        },
    }
    if spec["engine_family"] == "qwen4-35b-a3b":
        cfg["lang_guard"] = {
            "enabled": True,
            "mode": "auto",
            "relax_consecutive_hits": 0,
        }
        cfg["top_nsigma"] = 1.2
    if ephemeral:
        cfg["ephemeral"] = True
        cfg["log"] = None
        cfg["expert_profile_save"] = ""
        cfg["conversation_save"] = ""
    if vision:
        cfg["vision"] = {
            "exe": find_vision_engine(root),
            "mmproj": rel(p["mmproj_q8"]),
            "model": rel(p["native_shard"]),  # server.py requires vision.model
            "gpu": False,
            "max_tokens": 1024,
            "threads": 8,
            "cache_max": 0 if ephemeral else 64,
        }
    return cfg


def write_config(root, vision=True, model=DEFAULT_MODEL, vram_budget_mib=None, gpu_preset=None, *, loop_adapter=False, draft_vocab=None, max_context=None, ephemeral=False):
    gp = GPU_PRESETS[normalize_gpu_preset(gpu_preset)] if gpu_preset else None
    mid = normalize_model_id_strict(model, vram_gib=(gp["vram_gib"] if gp else None), gpu_preset=gpu_preset)
    p = paths(root, mid)
    os.makedirs(os.path.dirname(p["config"]), exist_ok=True)
    with open(p["config"], "w", encoding="utf-8", newline="\n") as f:
        json.dump(make_config(root, vision, mid, vram_budget_mib, gpu_preset=gpu_preset,
                             loop_adapter=loop_adapter, draft_vocab=draft_vocab,
                             max_context=max_context, ephemeral=ephemeral), f, indent=2)
        f.write("\n")
    return p["config"]


# ---------------------------------------------------------------- main
def _model_arg(value):
    try:
        return normalize_model_id(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def _gpu_preset_arg(value):
    try:
        return normalize_gpu_preset(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(HERE))
    ap.add_argument("--model", type=_model_arg, default=None,
                    help="auto, ud-iq4-xs, iq3-s (default when no --gpu-preset), gyro-m, qwen4-35b-a3b, qwen4-35b-a3b-iq4-xs or m5-nano (aliases accepted)")
    ap.add_argument("--gpu-preset", type=_gpu_preset_arg, default=None,
                    help="Intel Arc B / Arc Pro B / Core Ultra 200V UMA preset: b570-10gb, b580-12gb, pro-b50-16gb, pro-b60-24gb, pro-b65-32gb, pro-b70-32gb, arc-140v-uma-32gb, arc-140v-uma-32gb-64k")
    ap.add_argument("--draft-vocab", default=None,
                    help="qwen4-35b-a3b only: optional frequency-calibrated draft_vocab.bin path (from tools/make_draft_vocab.py)")
    ap.add_argument("--list-models", action="store_true", help="print the model catalog and exit")
    ap.add_argument("--list-gpu-presets", action="store_true", help="print Intel Arc B / Arc Pro B GPU presets and exit")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--write-config-only", action="store_true")
    ap.add_argument("--vram-budget-mib", type=int, default=None, metavar="N",
                    help="append --vram-budget-mib N to the engine args of the generated config")
    ap.add_argument("--max-context", type=int, default=None, metavar="TOKENS",
                    help="override --max-context in the generated config (e.g. 65536 for 64K on 32 GB UMA)")
    ap.add_argument("--ephemeral", action="store_true",
                    help="enable confidential zero-disk mode (0 B logs/conversations/learned profile on disk + exit zero-clear)")
    ap.add_argument("--loop-adapter", action="store_true",
                    help="qwen4-35b-a3b only: also fetch the Adaptive Looped sidecar (24 MB, Apache-2.0) "
                         "and enable it (--loop-adapter/--loop-mode auto) in the generated config")
    ap.add_argument("--cvec-from", default=None, metavar="PATH_OR_HTTPS_URL",
                    help="optional local .gguf path or https:// URL to header-validate (2560d vs 2048d) "
                         "and import into models/control_vectors/")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    a = ap.parse_args(argv)
    if a.list_models:
        list_models()
        return 0
    if a.list_gpu_presets:
        list_gpu_presets()
        return 0
    root = os.path.abspath(a.root)
    vision = not a.no_vision
    gp = GPU_PRESETS[a.gpu_preset] if a.gpu_preset else None
    gp_vram = gp["vram_gib"] if gp else None
    model = normalize_model_id_strict(a.model, vram_gib=gp_vram, gpu_preset=a.gpu_preset)
    spec = MODEL_CATALOG[model]
    if a.model == "auto" or (a.model is None and gp is not None):
        print("%s -> %s" % ("auto" if a.model == "auto" else ("preset %s" % a.gpu_preset), model))
    loop = bool(a.loop_adapter)
    if loop and "loop_adapter_repo" not in spec:
        print("note: --loop-adapter is only available for qwen4-35b-a3b; ignored for %s" % model)
        loop = False

    if a.cvec_from and not a.check_only:
        try:
            import_cvec_for_model(root, model, a.cvec_from, token=a.hf_token)
        except ValueError as e:
            print("ERROR: %s" % e, file=sys.stderr)
            return 2

    if a.write_config_only:
        os.makedirs(cvec_dir(root), exist_ok=True)
        print("wrote", write_config(root, vision, model, a.vram_budget_mib, gpu_preset=a.gpu_preset,
                                      loop_adapter=loop, draft_vocab=a.draft_vocab,
                                      max_context=a.max_context, ephemeral=bool(a.ephemeral)))
        return 0

    p, items, missing = status(root, vision, model, loop_adapter=loop)
    free, dl, need = space_report(root, missing, vision, model, loop_adapter=loop)
    print("root: %s" % root)
    print("model: %s (%s)" % (model, spec["title"]))
    for k, path, size in items:
        print("  %-12s %s" % (k, "OK" if _present(path, size) else "MISSING (%.1f GiB)" % (size / GIB)))
    print("  %-12s %s" % (
        "tokenizer" if spec.get("direct_gguf") else "pack",
        "OK" if os.path.isfile(os.path.join(p["models"], "tokenizer", "vocab.json") if spec.get("direct_gguf")
                               else os.path.join(p["pack"], "index.txt")) else "not built"))
    cv_found = find_matching_cvec(root, model)
    cv_lo, cv_hi = spec["cvec_layers"]
    print("  cvec_preset  %s" % (
        ("OK (%s, %dd L%d..%d)" % (os.path.basename(cv_found), spec["cvec_dim"], cv_lo, cv_hi))
        if cv_found else ("optional (%dd L%d..%d in models/control_vectors/)" % (spec["cvec_dim"], cv_lo, cv_hi))))
    print("free %.1f GiB; download %.1f GiB; download + pack ~ %.1f GiB" % (free / GIB, dl / GIB, need / GIB))
    if a.check_only:
        return 0 if not missing else 1

    if not a.skip_download:
        if free < dl:
            print("ERROR: %.1f GiB free but %.1f GiB must be downloaded" % (free / GIB, dl / GIB), file=sys.stderr)
            return 2
        if free < need:
            print("warning: free space is below the download + pack estimate; the pack step may fail")
        jobs = [(spec["repo"], rel, p["shard%d" % i], size) for i, (rel, size) in enumerate(spec["shards"], 1)]
        if vision and spec.get("vision_supported", True):
            mm_repo, mm_rel, mm_size, _, _ = mmproj_info(spec)
            jobs.append((mm_repo, mm_rel, p["mmproj_bf16"], mm_size))
        if loop:
            for (name, size), (_, dest, _) in zip(spec["loop_adapter_files"], _loop_items(spec, p)):
                jobs.append((spec["loop_adapter_repo"], name, dest, size))
        for repo, rel, dest, size in jobs:
            download("https://huggingface.co/%s/resolve/main/%s" % (repo, rel), dest, size, a.hf_token)
    else:
        _, _, missing = status(root, vision, model, loop_adapter=loop)
        if missing:
            print("ERROR: missing: %s" % ", ".join(k for k, _, _ in missing), file=sys.stderr)
            return 2

    if spec.get("download_only_preview"):
        print("GGUF pre-download complete "
              "(pack conversion skipped for preview-only %s entry)" % spec["engine_family"])
        return 0

    sys.path.insert(0, HERE)
    import build_pack
    if spec.get("direct_gguf"):
        print("extracting tokenizer for direct-GGUF model ...")
        print(build_pack.extract_tokenizer_only(p["native_shard"], p["models"]))
    else:
        print("building pack ...")
        pack_shards = [p["shards"][i] for i in spec["pack_shards"]] if spec.get("pack_shards") else p["shards"]
        print(build_pack.build_pack(pack_shards[0], out_dir=p["pack"], shards=pack_shards))
        os.makedirs(os.path.dirname(p["profile"]), exist_ok=True)
        build_pack.write_initial_expert_profile(p["profile"], n_layers=spec["n_layers"], n_expert=spec["n_expert"])
        if vision and spec.get("vision_supported", True):
            print("converting mmproj ...", build_pack.convert_mmproj_to_q8_0(p["mmproj_bf16"], p["mmproj_q8"]))
    eff_draft_vocab = a.draft_vocab
    if (
        gp is not None
        and gp.get("uma_igpu")
        and spec["engine_family"] == "qwen4-35b-a3b"
        and (eff_draft_vocab is None or str(eff_draft_vocab).strip().lower() not in ("off", "none", "0"))
    ):
        if eff_draft_vocab is None:
            dv_dest = os.path.join(root, "data", "draft_vocab_ja_32768.bin")
            import make_draft_vocab
            print("generating UMA 32K draft_vocab ...")
            rc_dv = make_draft_vocab.main([
                "--gguf", p["native_shard"],
                "--out", dv_dest,
                "--size", "32768",
                "--profile", "ja-code-en",
            ])
            if rc_dv != 0:
                raise RuntimeError("make_draft_vocab failed (rc=%d)" % rc_dv)
            eff_draft_vocab = dv_dest
    os.makedirs(cvec_dir(root), exist_ok=True)
    print("wrote", write_config(root, vision, model, a.vram_budget_mib, gpu_preset=a.gpu_preset,
                                  loop_adapter=loop, draft_vocab=eff_draft_vocab,
                                  max_context=a.max_context, ephemeral=bool(a.ephemeral)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
