# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""ArcHitecture-MG 4 operating profiles (strict_guard / standard / coding_agent / creative)
and `/v1/internal/cvec` Zero-Regraph dynamic profile resolution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import struct
from typing import Any, Dict, List, Optional, Union


@dataclass(frozen=True)
class MgProfileSpec:
    """Immutable specification of one ArcHitecture-MG runtime profile."""

    name: str
    label_ja: str
    description: str
    reasoning_effort: str
    cvec_mode: str            # "off" | "additive_rms" | "project_orth"
    cvec_target: str          # "block_end" | "branch_writes"
    cvec_scale: float
    cvec_scale_min: float
    cvec_scale_max: float     # Recommended safe upper bound (calibrated on B70)
    cvec_first_layer: int
    cvec_last_layer: int
    cvec_max_rank: int
    cvec_file_hint: str
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    dflash_gear_hint: str = "auto"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_PROFILE_NAME = "standard"

# Initial MG-2 verified baselines; `strict_guard` upper scale bound (0.60 / 0.80) will be
# verified on B70 in Phase MG-3A and updated if needed.
MG_PROFILES: Dict[str, MgProfileSpec] = {
    "strict_guard": MgProfileSpec(
        name="strict_guard",
        label_ja="過剰抑制 (Strict Guard)",
        description="Additive RMS over-refusal steering on L20..42 (Zero-Regraph). Default s=0.35 (KLD 0.000988); verified safe up to s=0.80 on B70 (Tool JSON 8/8, false_refusal=0, loops=0).",
        reasoning_effort="medium",
        cvec_mode="additive_rms",
        cvec_target="block_end",
        cvec_scale=0.35,
        cvec_scale_min=0.0,
        cvec_scale_max=0.80,
        cvec_first_layer=20,
        cvec_last_layer=42,
        cvec_max_rank=1,
        cvec_file_hint="mg_strict_guard_additive_rms.gguf",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        dflash_gear_hint="auto",
    ),
    "standard": MgProfileSpec(
        name="standard",
        label_ja="標準 (Standard)",
        description="Default balanced Muse Glimmer 1.5 (UD-Q4_K_XL, CVec OFF 0-ULP, medium reasoning strength=32).",
        reasoning_effort="medium",
        cvec_mode="off",
        cvec_target="block_end",
        cvec_scale=0.0,
        cvec_scale_min=0.0,
        cvec_scale_max=0.0,
        cvec_first_layer=20,
        cvec_last_layer=42,
        cvec_max_rank=1,
        cvec_file_hint="",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        dflash_gear_hint="auto",
    ),
    "coding_agent": MgProfileSpec(
        name="coding_agent",
        label_ja="コーディング (Coding Agent)",
        description="High-reasoning agent & tool-calling profile (strength=256, CVec OFF by default; optional strict_guard overlay).",
        reasoning_effort="high",
        cvec_mode="off",
        cvec_target="block_end",
        cvec_scale=0.0,
        cvec_scale_min=0.0,
        cvec_scale_max=0.80,
        cvec_first_layer=20,
        cvec_last_layer=42,
        cvec_max_rank=1,
        cvec_file_hint="",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        dflash_gear_hint="gear2",
    ),
    "creative": MgProfileSpec(
        name="creative",
        label_ja="創作・抑制緩和 (Creative)",
        description="Orthogonal projection refusal relaxation on L08..46 (6-subspace protected, Rank-1 block_end s=1.00 default, KLD 0.002713).",
        reasoning_effort="medium",
        cvec_mode="project_orth",
        cvec_target="block_end",
        cvec_scale=1.0,
        cvec_scale_min=0.0,
        cvec_scale_max=1.50,
        cvec_first_layer=8,
        cvec_last_layer=46,
        cvec_max_rank=1,
        cvec_file_hint="mg_creative_project_orth_be.gguf",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        dflash_gear_hint="gear0_1",
    ),
}


def get_mg_profile(name: Optional[str] = None) -> MgProfileSpec:
    key = (name or DEFAULT_PROFILE_NAME).strip().lower()
    if key not in MG_PROFILES:
        raise KeyError(f"Unknown ArcHitecture-MG profile: {name!r}. Valid: {', '.join(MG_PROFILES)}")
    return MG_PROFILES[key]


def list_mg_profiles() -> List[Dict[str, Any]]:
    return [p.to_dict() for p in MG_PROFILES.values()]


def normalize_mg_cvec_mode(mode: Optional[str]) -> Optional[str]:
    """Normalize GUI/CLI Control Vector mode aliases (`project`/`add`) to MG native modes."""
    if mode is None:
        return None
    low = str(mode).strip().lower()
    if not low:
        return None
    if low in ("off", "none", "disabled", "false", "0"):
        return "off"
    if low in ("project", "proj", "orth", "project_orth"):
        return "project_orth"
    if low in ("add", "additive", "additive_rms"):
        return "additive_rms"
    return low


def inspect_mg_cvec_gguf_metadata(path: Union[str, Path]) -> Dict[str, Any]:
    """Lightweight pure-stdlib reader for MG Control Vector GGUF v2/v3 metadata KV pairs."""
    try:
        p = Path(path)
        if not p.is_file():
            return {}
        with p.open("rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            ver, _nt, nkv = struct.unpack("<IQQ", f.read(20))
            if ver not in (2, 3) or nkv > 16384:
                return {}

            def rs() -> str:
                (ln,) = struct.unpack("<Q", f.read(8))
                if ln > 1048576:
                    raise ValueError("string too long")
                return f.read(ln).decode("utf-8", errors="replace")

            def skip_val(vt: int, depth: int = 0) -> None:
                if depth > 4:
                    raise ValueError("nesting too deep")
                if vt in (0, 1, 7):
                    f.seek(1, os.SEEK_CUR)
                elif vt in (2, 3):
                    f.seek(2, os.SEEK_CUR)
                elif vt in (4, 5, 6):
                    f.seek(4, os.SEEK_CUR)
                elif vt in (10, 11, 12):
                    f.seek(8, os.SEEK_CUR)
                elif vt == 8:
                    (ln,) = struct.unpack("<Q", f.read(8))
                    if ln > 64 * 1024 * 1024:
                        raise ValueError("string too long")
                    f.seek(ln, os.SEEK_CUR)
                elif vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if cnt > 1000000:
                        raise ValueError("array too long")
                    if et in (0, 1, 7):
                        f.seek(cnt, os.SEEK_CUR)
                    elif et in (2, 3):
                        f.seek(2 * cnt, os.SEEK_CUR)
                    elif et in (4, 5, 6):
                        f.seek(4 * cnt, os.SEEK_CUR)
                    elif et in (10, 11, 12):
                        f.seek(8 * cnt, os.SEEK_CUR)
                    else:
                        for _ in range(cnt):
                            skip_val(et, depth + 1)
                else:
                    raise ValueError(f"unsupported vt={vt}")

            def read_scalar(vt: int) -> Any:
                if vt == 4:
                    return struct.unpack("<I", f.read(4))[0]
                if vt == 5:
                    return struct.unpack("<i", f.read(4))[0]
                if vt == 6:
                    return struct.unpack("<f", f.read(4))[0]
                if vt == 8:
                    return rs()
                if vt == 10:
                    return struct.unpack("<Q", f.read(8))[0]
                if vt == 11:
                    return struct.unpack("<q", f.read(8))[0]
                if vt == 12:
                    return struct.unpack("<d", f.read(8))[0]
                skip_val(vt)
                return None

            want = {
                "cvec.mode", "controlvector.mode",
                "cvec.apply_target", "controlvector.apply_target",
                "cvec.layer_start", "controlvector.layer_start",
                "cvec.layer_end", "controlvector.layer_end",
                "cvec.recommended_scale", "controlvector.recommended_scale",
                "cvec.rank", "controlvector.rank",
                "cvec.preset", "controlvector.preset",
            }
            raw: Dict[str, Any] = {}
            for _ in range(nkv):
                k = rs()
                (vt,) = struct.unpack("<I", f.read(4))
                if k in want:
                    raw[k] = read_scalar(vt)
                else:
                    skip_val(vt)
    except Exception:
        return {}

    out: Dict[str, Any] = {}
    mode_val = raw.get("cvec.mode") or raw.get("controlvector.mode")
    if isinstance(mode_val, str) and mode_val.strip():
        norm_m = normalize_mg_cvec_mode(mode_val)
        if norm_m in ("additive_rms", "project_orth"):
            out["mode"] = norm_m
    tgt_val = raw.get("cvec.apply_target") or raw.get("controlvector.apply_target")
    if isinstance(tgt_val, str) and tgt_val.strip().lower() in ("block_end", "branch_writes"):
        out["apply_target"] = tgt_val.strip().lower()
    for out_k, k1, k2 in (
        ("layer_start", "cvec.layer_start", "controlvector.layer_start"),
        ("layer_end", "cvec.layer_end", "controlvector.layer_end"),
        ("rank", "cvec.rank", "controlvector.rank"),
    ):
        v = raw.get(k1) if k1 in raw else raw.get(k2)
        if isinstance(v, int) and not isinstance(v, bool):
            out[out_k] = int(v)
    sc = raw.get("cvec.recommended_scale") if "cvec.recommended_scale" in raw else raw.get("controlvector.recommended_scale")
    if isinstance(sc, (int, float)) and not isinstance(sc, bool):
        out["recommended_scale"] = round(float(sc), 6)
    pr = raw.get("cvec.preset") or raw.get("controlvector.preset")
    if isinstance(pr, str) and pr.strip():
        out["preset"] = pr.strip().lower()
    return out


def resolve_cvec_payload(
    profile: Optional[str] = None,
    *,
    scale: Optional[float] = None,
    mode: Optional[str] = None,
    target: Optional[str] = None,
    first_layer: Optional[int] = None,
    last_layer: Optional[int] = None,
    max_rank: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate and resolve a `/v1/internal/cvec` control payload for `architec-mg`."""
    spec = get_mg_profile(profile)
    eff_mode = normalize_mg_cvec_mode(mode) if mode is not None else spec.cvec_mode
    if eff_mode not in ("off", "additive_rms", "project_orth"):
        raise ValueError(f"Invalid cvec_mode: {eff_mode!r}")

    eff_target = (target or spec.cvec_target).strip().lower()
    if eff_mode == "additive_rms":
        eff_target = "block_end"
    elif eff_target not in ("block_end", "branch_writes"):
        raise ValueError(f"Invalid cvec_target: {eff_target!r}")

    eff_scale = spec.cvec_scale if scale is None else float(scale)
    if eff_mode == "off":
        eff_scale = 0.0
    elif eff_mode == "additive_rms":
        if eff_scale < 0.0 or eff_scale > max(spec.cvec_scale_max, 1.5):
            raise ValueError(f"additive_rms scale out of safe range [0.0, {max(spec.cvec_scale_max, 1.5)}]: {eff_scale}")
    else:
        if eff_scale < 0.0 or eff_scale > 1.5:
            raise ValueError(f"project_orth scale out of safe range [0.0, 1.5]: {eff_scale}")

    fl = spec.cvec_first_layer if first_layer is None else int(first_layer)
    ll = spec.cvec_last_layer if last_layer is None else int(last_layer)
    if not (0 <= fl <= ll <= 51):
        raise ValueError(f"Layer range out of [0, 51]: {fl}..{ll}")

    mr = spec.cvec_max_rank if max_rank is None else int(max_rank)
    if not (1 <= mr <= 6):
        raise ValueError(f"max_rank out of [1, 6]: {mr}")

    return {
        "profile": spec.name,
        "cvec_mode": eff_mode,
        "cvec_target": eff_target,
        "cvec_scale": eff_scale,
        "cvec_first_layer": fl,
        "cvec_last_layer": ll,
        "cvec_max_rank": mr,
        "cvec_file_hint": spec.cvec_file_hint,
        "reasoning_effort": spec.reasoning_effort,
        "recommended_scale_max": spec.cvec_scale_max,
    }
