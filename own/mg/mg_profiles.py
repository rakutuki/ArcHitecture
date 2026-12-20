# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""ArcHitecture-MG 4 operating profiles (strict_guard / standard / coding_agent / creative)
and `/v1/internal/cvec` Zero-Regraph dynamic profile resolution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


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
    eff_mode = (mode or spec.cvec_mode).strip().lower()
    if eff_mode not in ("off", "additive_rms", "project_orth"):
        raise ValueError(f"Invalid cvec_mode: {eff_mode!r}")

    eff_target = (target or spec.cvec_target).strip().lower()
    if eff_target not in ("block_end", "branch_writes"):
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
