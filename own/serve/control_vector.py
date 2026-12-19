# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Runtime Control Vector manager (Phase 27 / R2 & Wave 6.6: 5-profile preset auto-discovery, default OFF).

Provides 3-layer control priority:
  1) Environment Kill-Switch (ARCHI_CVEC_ENABLE=0)
  2) Per-request API override (experimental_speed_projection / cvec_scale / control_vector)
  3) CLI / JSON default config (strictly OFF by default; preset="auto" resolves 2560d/2048d GGUF locally)

Zero external dependencies (Python standard library only). No real control-vector GGUF files
are bundled with the repository or release artifacts.
"""
import json
import math
import os
import struct
import sys
import threading
from pathlib import Path

from .env_util import is_env_disabled

MAX_CVEC_GGUF_BYTES = 128 * 1024 * 1024

CVEC_FAMILIES = {
    "qwen38-2560d": {"dim": 2560, "n_layers": 48, "layers": (4, 44)},
    "qwen4-2048d": {"dim": 2048, "n_layers": 40, "layers": (4, 36)},
    "deepseek41-5120d": {"dim": 5120, "n_layers": 40, "layers": (4, 36)},
    "m5-3072d": {"dim": 3072, "n_layers": 40, "layers": (1, 39)},
}

# Short family aliases -> CVEC_FAMILIES keys.
CVEC_FAMILY_ALIASES = {"m5": "m5-3072d", "mistral5": "m5-3072d", "nemochonk": "m5-3072d"}

# Name tokens identifying a Mistral 5 Nano (NemoChonk / Tekken v15) pack, exe or protocol.
_M5_NAME_TOKENS = ("nemochonk", "mistral5", "mistral-5", "mistral_5", "m5-nano", "m5_nano", "architec-m5")
_M5_PROTOCOLS = ("m5", "mistral5", "mistral-5", "nemochonk", "tekken-v15")


def cvec_family_spec(name: str) -> dict:
    """CVEC_FAMILIES entry for a family key or alias (e.g. 'm5' -> 'm5-3072d'); KeyError if unknown."""
    key = CVEC_FAMILY_ALIASES.get(str(name).lower(), str(name))
    return CVEC_FAMILIES[key]


def is_kill_switched(env=None) -> bool:
    """Layer-1 kill-switch: ARCHI_CVEC_ENABLE=0|false|off|no (ARCHI_* wins over the hidden legacy fallback)."""
    return is_env_disabled("ARCHI_CVEC_ENABLE", env)


def _parse_bool_flag(val, name: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "on", "yes"):
            return True
        if s in ("0", "false", "off", "no"):
            return False
    raise ValueError(f"{name} must be boolean (or on/off), not {val!r}")


def _parse_finite_float(val, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        try:
            if isinstance(val, str):
                f = float(val.strip())
            else:
                raise TypeError
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a finite number, not {val!r}")
    else:
        f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, not {val!r}")
    return f


def _parse_mode(val) -> str:
    if isinstance(val, str):
        m = val.strip().lower()
        if m in ("project", "add"):
            return m
    raise ValueError(f'control_vector.mode must be "project" or "add", not {val!r}')


def _parse_dir(val) -> str:
    if isinstance(val, str):
        d = val.strip().lower()
        if d in ("per-layer", "shared"):
            return d
        if d.startswith("single:"):
            rest = d[7:]
            if rest.isdigit():
                return f"single:{int(rest)}"
    raise ValueError(f'control_vector.dir must be "per-layer", "shared", or "single:L", not {val!r}')


def _parse_preset(val, use_preset=None) -> str:
    if val is not None:
        if isinstance(val, bool):
            return "auto" if val else "off"
        if isinstance(val, str):
            s = val.strip().lower()
            if s in ("auto", "on", "true", "1", "yes"):
                return "auto"
            if s in ("off", "none", "manual", "false", "0", "no"):
                return "off"
        raise ValueError(f'control_vector.preset must be "auto" or "off", not {val!r}')
    if use_preset is not None:
        return "auto" if _parse_bool_flag(use_preset, "control_vector.use_preset") else "off"
    return "auto"


def _parse_layers(val) -> tuple[int, int]:
    if val is None or val == [] or val == "":
        return (4, 44)
    if isinstance(val, str):
        parts = [p.strip() for p in val.replace("..", ",").replace("-", ",").split(",") if p.strip()]
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            lo, hi = int(parts[0]), int(parts[1])
            if lo >= 1 and hi >= lo:
                return (lo, hi)
        raise ValueError(f"control_vector.layers must be [start, end] with 1 <= start <= end, not {val!r}")
    if isinstance(val, (list, tuple)) and len(val) == 2:
        lo, hi = val[0], val[1]
        if (
            not isinstance(lo, bool)
            and not isinstance(hi, bool)
            and isinstance(lo, int)
            and isinstance(hi, int)
            and lo >= 1
            and hi >= lo
        ):
            return (lo, hi)
    raise ValueError(f"control_vector.layers must be [start, end] with 1 <= start <= end, not {val!r}")


def _parse_info_summary(summary) -> tuple[str | None, list[int]]:
    """Parse engine INFO `cvec=project:4-44` into (mode, [lo, hi])."""
    if not isinstance(summary, str):
        return None, []
    s = summary.strip()
    if not s or s in ("0", "none"):
        return None, []
    parts = s.split(":")
    mode = parts[0] if parts[0] in ("project", "add") else None
    layers = []
    if len(parts) >= 2 and "-" in parts[1]:
        lo_s, hi_s = parts[1].split("-", 1)
        if lo_s.isdigit() and hi_s.isdigit():
            layers = [int(lo_s), int(hi_s)]
    return mode, layers


def _parse_info_rank(summary) -> int:
    """Return 2..6 when the engine INFO `cvec=` summary carries `:r2`..`:r6`, else 1."""
    if not isinstance(summary, str):
        return 1
    parts = summary.strip().split(":")
    for p in parts[1:]:
        pl = p.strip().lower()
        if pl in ("r2", "r3", "r4", "r5", "r6"):
            return int(pl[1:])
    return 1


def _parse_info_summary_full(summary) -> tuple[str | None, list[int], int]:
    """Parse engine INFO `cvec=project:8-33:single12:r2` into (mode, [lo, hi], rank)."""
    mode, layers = _parse_info_summary(summary)
    return mode, layers, _parse_info_rank(summary)


def compute_device_scale2_multiplier(effective_scale2: float, device_base_scale2: float) -> float:
    """Multiplier to send as the per-request `cvec_scale2` so the device second axis equals `effective_scale2`.

    The device-side second-axis scale already carries `device_base_scale2` (the GGUF scale2 ratio in
    project mode); the request multiplier must therefore divide it out to avoid double scaling.
    """
    base = float(device_base_scale2)
    if abs(base) <= 1e-12:
        return 0.0
    return float(effective_scale2) / base


def inspect_cvec_gguf_header(path) -> dict:
    """Zero-dependency GGUF v2/v3 header validator for Control Vector files.

    Verifies magic, general.architecture (when present == 'controlvector'), strict decimal
    direction.<layer> names, strict uniform 1D tensor shape [dim], and optional self-calibration
    metadata (controlvector.recommended_scale, layer_start, layer_end, preset, method).
    """
    res = {
        "ok": False,
        "error": "",
        "architecture": "",
        "n_directions": 0,
        "min_layer": -1,
        "max_layer": -1,
        "dim": 0,
        "recommended_scale": None,
        "layer_start": None,
        "layer_end": None,
        "preset": "",
        "method": "",
        "n_directions2": 0,
        "n_directions3": 0,
        "n_directions4": 0,
        "n_directions5": 0,
        "n_directions6": 0,
        "rank": 1,
        "meta_rank": 1,
        "recommended_scale2": None,
        "recommended_scale3": None,
        "recommended_scale4": None,
        "recommended_scale5": None,
        "recommended_scale6": None,
        "scale2_ratio": None,
        "scale3_ratio": None,
        "scale4_ratio": None,
        "scale5_ratio": None,
        "scale6_ratio": None,
        "basis_type": "",
        "apply_target": "",
    }
    try:
        p = Path(path)
        if not p.is_file():
            res["error"] = f"control vector file not found: {path}"
            return res
        sz = p.stat().st_size
        if sz <= 0 or sz >= MAX_CVEC_GGUF_BYTES:
            res["error"] = f"control vector file size out of range: {sz}"
            return res
        with p.open("rb") as f:
            def rd_exact(n: int) -> bytes:
                b = f.read(n)
                if len(b) != n:
                    raise EOFError("unexpected EOF in GGUF header")
                return b

            def rd_u32() -> int:
                return struct.unpack("<I", rd_exact(4))[0]

            def rd_i32() -> int:
                return struct.unpack("<i", rd_exact(4))[0]

            def rd_f32() -> float:
                return struct.unpack("<f", rd_exact(4))[0]

            def rd_u64() -> int:
                return struct.unpack("<Q", rd_exact(8))[0]

            def rd_i64() -> int:
                return struct.unpack("<q", rd_exact(8))[0]

            def rd_f64() -> float:
                return struct.unpack("<d", rd_exact(8))[0]

            def rd_str() -> str:
                ln = rd_u64()
                if ln > 64 * 1024 * 1024:
                    raise ValueError("GGUF string too large")
                return rd_exact(ln).decode("utf-8", errors="strict") if ln else ""

            def rd_int_val(vtype: int):
                if vtype == 4:
                    return rd_u32()
                if vtype == 5:
                    return rd_i32()
                if vtype == 10:
                    return rd_u64()
                if vtype == 11:
                    return rd_i64()
                return None

            def skip_val(vtype: int, depth: int = 0) -> None:
                if depth > 4:
                    raise ValueError("GGUF array nesting too deep")
                if vtype in (0, 1, 7):
                    f.seek(1, os.SEEK_CUR)
                elif vtype in (2, 3):
                    f.seek(2, os.SEEK_CUR)
                elif vtype in (4, 5, 6):
                    f.seek(4, os.SEEK_CUR)
                elif vtype in (10, 11, 12):
                    f.seek(8, os.SEEK_CUR)
                elif vtype == 8:
                    ln = rd_u64()
                    if ln > 64 * 1024 * 1024:
                        raise ValueError("GGUF string value too large")
                    f.seek(ln, os.SEEK_CUR)
                elif vtype == 9:
                    et = rd_u32()
                    cnt = rd_u64()
                    if cnt > 1_000_000:
                        raise ValueError("GGUF array too large")
                    for _ in range(cnt):
                        skip_val(et, depth + 1)
                else:
                    raise ValueError(f"unsupported GGUF metadata type {vtype}")

            if rd_exact(4) != b"GGUF":
                res["error"] = "not a valid GGUF file (bad magic)"
                return res
            ver = rd_u32()
            if ver not in (2, 3):
                res["error"] = f"unsupported GGUF version v{ver}"
                return res
            n_tensors = rd_u64()
            n_kv = rd_u64()
            if n_tensors > 16384 or n_kv > 16384:
                res["error"] = "GGUF header tensor/kv count exceeds control vector bounds"
                return res

            for _ in range(n_kv):
                key = rd_str()
                vtype = rd_u32()
                if key == "general.architecture" and vtype == 8:
                    res["architecture"] = rd_str()
                elif key == "controlvector.recommended_scale" and vtype in (6, 12):
                    val = rd_f32() if vtype == 6 else rd_f64()
                    if math.isfinite(val) and -10.0 <= val <= 10.0:
                        res["recommended_scale"] = round(float(val), 6)
                elif key == "controlvector.layer_start" and vtype in (4, 5, 10, 11):
                    iv = rd_int_val(vtype)
                    if iv is not None and 0 <= iv <= 10000:
                        res["layer_start"] = int(iv)
                elif key == "controlvector.layer_end" and vtype in (4, 5, 10, 11):
                    iv = rd_int_val(vtype)
                    if iv is not None and 0 <= iv <= 10000:
                        res["layer_end"] = int(iv)
                elif key == "controlvector.preset" and vtype == 8:
                    res["preset"] = rd_str()
                elif key == "controlvector.method" and vtype == 8:
                    res["method"] = rd_str()
                elif key == "controlvector.rank" and vtype in (4, 5, 10, 11):
                    iv = rd_int_val(vtype)
                    if iv is not None and 1 <= iv <= 6:
                        res["meta_rank"] = int(iv)
                elif key in (
                    "controlvector.recommended_scale2",
                    "controlvector.recommended_scale3",
                    "controlvector.recommended_scale4",
                    "controlvector.recommended_scale5",
                    "controlvector.recommended_scale6",
                    "controlvector.scale2_ratio",
                    "controlvector.scale3_ratio",
                    "controlvector.scale4_ratio",
                    "controlvector.scale5_ratio",
                    "controlvector.scale6_ratio",
                ) and vtype in (6, 12):
                    val = rd_f32() if vtype == 6 else rd_f64()
                    if math.isfinite(val) and -10.0 <= val <= 10.0:
                        res[key.split(".", 1)[1]] = round(float(val), 6)
                elif key == "controlvector.basis_type" and vtype == 8:
                    res["basis_type"] = rd_str()
                elif key in ("cvec.apply_target", "controlvector.apply_target") and vtype == 8:
                    res["apply_target"] = rd_str()
                else:
                    skip_val(vtype, 0)

            arch = res["architecture"]
            if arch and arch.lower() != "controlvector":
                res["error"] = f"not a controlvector GGUF (general.architecture={arch})"
                return res

            for _ in range(n_tensors):
                name = rd_str()
                n_dims = rd_u32()
                if n_dims == 0 or n_dims > 4:
                    res["error"] = f"invalid tensor rank {n_dims} for {name}"
                    return res
                ne = [rd_u64() for _ in range(n_dims)]
                _gtype = rd_u32()
                _offset = rd_u64()
                axis_idx = 0
                prefix_len = 0
                if name.startswith("direction."):
                    axis_idx, prefix_len = 1, 10
                elif name.startswith("direction2."):
                    axis_idx, prefix_len = 2, 11
                elif name.startswith("direction3."):
                    axis_idx, prefix_len = 3, 11
                elif name.startswith("direction4."):
                    axis_idx, prefix_len = 4, 11
                elif name.startswith("direction5."):
                    axis_idx, prefix_len = 5, 11
                elif name.startswith("direction6."):
                    axis_idx, prefix_len = 6, 11
                if axis_idx > 0:
                    lbl = "direction" if axis_idx == 1 else f"direction{axis_idx}"
                    suf = name[prefix_len:]
                    if not suf or not suf.isascii() or not suf.isdigit():
                        res["error"] = f"{lbl}.<layer> suffix must be decimal integer: {name}"
                        return res
                    layer = int(suf)
                    if layer > 10000:
                        res["error"] = f"{lbl}.<layer> index out of range: {name}"
                        return res
                    if n_dims != 1 or ne[0] == 0:
                        res["error"] = f"{name} must be a 1D vector (got {n_dims}D)"
                        return res
                    if res["dim"] == 0:
                        res["dim"] = int(ne[0])
                    elif res["dim"] != int(ne[0]):
                        res["error"] = f"inconsistent direction dimension ({res['dim']} vs {ne[0]} in {name})"
                        return res
                    if axis_idx >= 2:
                        res[f"n_directions{axis_idx}"] += 1
                        continue
                    if res["n_directions"] == 0 or layer < res["min_layer"]:
                        res["min_layer"] = layer
                    if res["n_directions"] == 0 or layer > res["max_layer"]:
                        res["max_layer"] = layer
                    res["n_directions"] += 1

            if res["n_directions"] == 0:
                res["error"] = "GGUF contains no direction.<layer> tensors"
                return res
            if res["n_directions6"] > 0:
                res["rank"] = 6
            elif res["n_directions5"] > 0:
                res["rank"] = 5
            elif res["n_directions4"] > 0:
                res["rank"] = 4
            elif res["n_directions3"] > 0:
                res["rank"] = 3
            elif res["n_directions2"] > 0:
                res["rank"] = 2
            for k in (2, 3, 4, 5, 6):
                rk = f"scale{k}_ratio"
                sk = f"recommended_scale{k}"
                if (
                    res[rk] is None
                    and res[sk] is not None
                    and res["recommended_scale"] is not None
                    and abs(res["recommended_scale"]) > 1e-12
                ):
                    res[rk] = round(res[sk] / res["recommended_scale"], 6)
            res["ok"] = True
            return res
    except Exception as exc:
        res["error"] = str(exc)
        return res


def _get_arg_flag(args: list[str], flag: str) -> str:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return str(args[i + 1])
    return ""


def _name_is_abliterated(low: str) -> bool:
    for tok in ("abliterated", "_abl", "-abl"):
        if tok in low:
            return True
    return False


def infer_cvec_family_from_cfg(cfg: dict, args: list[str] | None = None) -> tuple[str | None, bool]:
    """Classify active pack/config into ('qwen38-2560d' | 'qwen4-2048d' | 'deepseek41-5120d' | 'm5-3072d' | None,
    is_abliterated)."""
    eff_args = list(args) if args is not None else list(cfg.get("args") or [])
    cwd = Path(cfg.get("cwd") or ".")
    pack_raw = _get_arg_flag(eff_args, "--pack-dir") or _get_arg_flag(eff_args, "--pack")
    native_raw = _get_arg_flag(eff_args, "--native")
    exe_name = Path(str(cfg.get("exe") or "")).name.lower()
    model_name = str(cfg.get("model_name") or "").lower()
    protocol = str(cfg.get("protocol") or "").lower()

    pack_path = (Path(pack_raw) if os.path.isabs(pack_raw) else (cwd / pack_raw)) if pack_raw else None
    pack_folder = Path(pack_raw).name.lower() if pack_raw else ""
    native_name = Path(native_raw).name.lower() if native_raw else ""
    shard0_name = ""
    has_gyro_marker = False
    has_ds4_manifest = False
    has_m5_manifest = False
    if pack_path is not None:
        src_json = pack_path / "experts.bin.src.json"
        if src_json.is_file():
            try:
                doc = json.loads(src_json.read_text(encoding="utf-8", errors="replace"))
                shards = doc.get("shards")
                if isinstance(shards, list) and shards and isinstance(shards[0], dict):
                    shard0_name = str(shards[0].get("name") or "").lower()
                if "deepseek41" in str(doc.get("architecture") or "").lower():
                    has_ds4_manifest = True
            except Exception:
                pass
        for mf in ("pack_manifest.json", "model_config.json"):
            mp = pack_path / mf
            if mp.is_file():
                try:
                    head = mp.read_text(encoding="utf-8", errors="replace")[:65536].lower()
                    if any(k in head for k in ("deepseek41", "architec-ds4", "deepseek-v4.1")):
                        has_ds4_manifest = True
                    elif any(k in head for k in ("nemochonk", "mistral5", "architec-m5")):
                        has_m5_manifest = True
                except Exception:
                    pass
        if (pack_path / "hadamard.txt").is_file() and (pack_path / "native_experts.txt").is_file():
            has_gyro_marker = True

    combined = f"{pack_folder} {native_name} {shard0_name} {model_name} {exe_name} {protocol}"
    if _name_is_abliterated(combined):
        return None, True

    if has_ds4_manifest or any(
        t in combined
        for t in ("deepseek41", "deepseek-v4.1", "deepseek_v4.1", "architec-ds4", "architec-x", "architecture-x")
    ):
        return "deepseek41-5120d", False

    # before the qwen4 quant-name heuristics (an M5 UD-Q4_K_XL pack must not be classified as 2048d)
    if has_m5_manifest or protocol in _M5_PROTOCOLS or any(t in combined for t in _M5_NAME_TOKENS):
        return "m5-3072d", False

    if any(t in combined for t in ("qwen4", "35b-a3b", "35b_a3b", "ud-q4_k_xl", "ud_q4_k_xl", "architec-q4")):
        return "qwen4-2048d", False

    if has_gyro_marker or any(t in combined for t in ("gyro-m", "gyro_m", "tq2_0")):
        return "qwen38-2560d", False

    if any(t in combined for t in ("ud-iq4_xs", "ud_iq4_xs", "ud-iq4-xs", "iq4_xs", "iq4-xs")):
        return "qwen38-2560d", False

    is_xxs = ("iq3_xxs" in combined) or ("iq3-xxs" in combined)
    if not is_xxs and any(t in combined for t in ("gsq_rco_iq3_s", "gsq-rco-iq3_s", "gsq-rco-iq3-s", "iq3_s", "iq3-s", "qwen3.8")):
        return "qwen38-2560d", False

    return None, False


def find_local_default_cvec_gguf(
    pack_dir: Path | None,
    cwd: Path,
    repo_root: Path | None = None,
    *,
    expected_dim: int = 0,
    n_layers: int = 0,
    default_layers: tuple[int, int] = (4, 44),
) -> str:
    """Scan convention directories for a header-validated Control Vector .gguf matching expected_dim & layer bounds."""
    def _matches(p: Path) -> bool:
        if not p.is_file() or p.suffix.lower() != ".gguf":
            return False
        insp = inspect_cvec_gguf_header(p)
        if not insp["ok"]:
            return False
        if expected_dim > 0 and insp["dim"] != expected_dim:
            return False
        if n_layers > 0:
            if insp["min_layer"] >= n_layers:
                return False
            if insp["max_layer"] < default_layers[0] or insp["min_layer"] > default_layers[1]:
                return False
        return True

    if pack_dir is not None:
        direct = pack_dir / "control_vector.gguf"
        if _matches(direct):
            return str(direct.resolve())

    scan_dirs: list[Path] = []
    for base in [cwd] + ([repo_root] if repo_root is not None else []):
        scan_dirs.append(base / "models" / "control_vectors")
        scan_dirs.append(base / "models" / "abliteration")
    if pack_dir is not None and pack_dir.parent != pack_dir and pack_dir.parent.parent != pack_dir.parent:
        data_root = pack_dir.parent.parent
        scan_dirs.append(data_root / "control_vectors")
        scan_dirs.append(data_root / "abliteration")
    for base in [cwd] + ([repo_root] if repo_root is not None else []):
        scan_dirs.append(base / "data" / "control_vectors")
        scan_dirs.append(base / "data" / "abliteration")

    seen: set[str] = set()
    for d in scan_dirs:
        key = os.path.normcase(os.path.abspath(str(d)))
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        cands = sorted((e for e in d.iterdir() if _matches(e)), key=lambda x: x.name)
        if cands:
            return str(cands[0].resolve())
    return ""


class ControlVectorConfig:
    """Validated configuration for Runtime Control Vector (strictly OFF by default)."""

    def __init__(
        self,
        enabled: bool = False,
        path: str = "",
        mode: str = "project",
        dir_mode: str = "per-layer",
        layers: tuple[int, int] = (4, 44),
        default_scale: float = 1.0,
        explicit_enabled: bool = False,
        preset: str = "auto",
        explicit_layers: bool = False,
        explicit_scale: bool = False,
        default_scale2: float | None = None,
        explicit_scale2: bool = False,
        rank: int = 1,
        scale2_ratio: float = 1.0,
        scale3_ratio: float = 1.0,
        scale4_ratio: float = 1.0,
        scale5_ratio: float = 1.0,
        scale6_ratio: float = 1.0,
        basis_type: str = "",
        recommended_scale2: float | None = None,
        device_base_scale2: float = 1.0,
    ):
        self.enabled = bool(enabled)
        self.path = str(path or "").strip()
        self.mode = _parse_mode(mode)
        self.dir = _parse_dir(dir_mode)
        self.layers = _parse_layers(layers)
        self.default_scale = _parse_finite_float(default_scale, "control_vector.default_scale")
        self.explicit_enabled = bool(explicit_enabled)
        self.preset = _parse_preset(preset)
        self.explicit_layers = bool(explicit_layers)
        self.explicit_scale = bool(explicit_scale)
        self.default_scale2 = None if default_scale2 is None else _parse_finite_float(default_scale2, "control_vector.default_scale2")
        self.explicit_scale2 = bool(explicit_scale2)
        self.rank = int(rank)
        self.scale2_ratio = float(scale2_ratio)
        self.scale3_ratio = float(scale3_ratio)
        self.scale4_ratio = float(scale4_ratio)
        self.scale5_ratio = float(scale5_ratio)
        self.scale6_ratio = float(scale6_ratio)
        self.basis_type = str(basis_type or "")
        self.recommended_scale2 = None if recommended_scale2 is None else float(recommended_scale2)
        self.device_base_scale2 = float(device_base_scale2)

    @classmethod
    def from_dict(cls, raw, cli_overrides=None):
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f'"control_vector" config must be an object, not {type(raw).__name__}')
        ov = cli_overrides if isinstance(cli_overrides, dict) else {}

        explicit_enabled = ("enabled" in raw) or (ov.get("enabled") is not None)
        explicit_layers = ("layers" in raw and raw.get("layers") not in (None, "", [])) or (ov.get("layers") is not None)
        explicit_scale = ("default_scale" in raw and raw.get("default_scale") is not None) or (ov.get("default_scale") is not None)
        raw_s2 = raw.get("default_scale2", raw.get("scale2"))
        explicit_scale2 = (raw_s2 is not None) or (ov.get("default_scale2") is not None)
        enabled = _parse_bool_flag(raw.get("enabled", False), "control_vector.enabled")
        path = str(raw.get("path", "") or "").strip()
        mode = raw.get("mode", "project")
        dir_mode = raw.get("dir", "per-layer")
        layers = raw.get("layers", [4, 44])
        default_scale = raw.get("default_scale", 1.0)
        preset = _parse_preset(raw.get("preset"), raw.get("use_preset"))

        if ov.get("path") is not None:
            path = str(ov["path"]).strip()
        if ov.get("enabled") is not None:
            enabled = _parse_bool_flag(ov["enabled"], "--cvec-enabled")
        if ov.get("mode") is not None:
            mode = ov["mode"]
        if ov.get("dir") is not None:
            dir_mode = ov["dir"]
        if ov.get("layers") is not None:
            layers = ov["layers"]
        if ov.get("default_scale") is not None:
            default_scale = ov["default_scale"]
        if ov.get("preset") is not None:
            preset = _parse_preset(ov["preset"])
        default_scale2 = raw_s2
        if ov.get("default_scale2") is not None:
            default_scale2 = ov["default_scale2"]

        return cls(
            enabled=enabled,
            path=path,
            mode=mode,
            dir_mode=dir_mode,
            layers=layers,
            default_scale=default_scale,
            explicit_enabled=explicit_enabled,
            preset=preset,
            explicit_layers=explicit_layers,
            explicit_scale=explicit_scale,
            default_scale2=default_scale2,
            explicit_scale2=explicit_scale2,
        )


def _apply_selfcalib_gguf_metadata(
    cvec_cfg: ControlVectorConfig,
    gguf_path: Path,
    *,
    max_layer_bound: int = 0,
    allow_override_layers: bool = False,
) -> None:
    """Apply embedded recommended_scale and effective layer range from self-calibrated GGUF metadata.

    Only activates when `controlvector.recommended_scale` is present in the GGUF header, leaving
    legacy teacher 2560d/2048d GGUF files 100% backward-compatible (scale=1.0, [4, 44]/[4, 36]).
    Explicit user `default_scale` / `layers` overrides always take precedence.
    """
    if not gguf_path.is_file():
        return
    insp = inspect_cvec_gguf_header(gguf_path)
    if not insp["ok"]:
        return
    cvec_cfg.rank = int(insp["rank"])
    cvec_cfg.basis_type = str(insp["basis_type"] or "")
    cvec_cfg.recommended_scale2 = insp["recommended_scale2"]
    if insp["scale2_ratio"] is not None:
        ratio = float(insp["scale2_ratio"])
    elif insp["recommended_scale2"] is not None and insp["recommended_scale"] not in (None, 0.0):
        ratio = float(insp["recommended_scale2"]) / float(insp["recommended_scale"])
    else:
        ratio = 1.0
    cvec_cfg.scale2_ratio = ratio
    cvec_cfg.scale3_ratio = float(insp["scale3_ratio"]) if insp.get("scale3_ratio") is not None else 1.0
    cvec_cfg.scale4_ratio = float(insp["scale4_ratio"]) if insp.get("scale4_ratio") is not None else 1.0
    cvec_cfg.scale5_ratio = float(insp["scale5_ratio"]) if insp.get("scale5_ratio") is not None else 1.0
    cvec_cfg.scale6_ratio = float(insp["scale6_ratio"]) if insp.get("scale6_ratio") is not None else 1.0
    if cvec_cfg.mode == "project":
        # the engine uploads the per-layer second-axis scale as norm * scale2_ratio at load time
        cvec_cfg.device_base_scale2 = ratio
    elif cvec_cfg.rank == 2 and cvec_cfg.explicit_scale2 and cvec_cfg.default_scale2 not in (None, 0.0):
        cvec_cfg.device_base_scale2 = 1.0
    else:
        cvec_cfg.device_base_scale2 = 0.0
    if insp["recommended_scale"] is None:
        return
    if not cvec_cfg.explicit_scale:
        cvec_cfg.default_scale = float(insp["recommended_scale"])
    if not cvec_cfg.explicit_layers or allow_override_layers:
        lo = insp["layer_start"] if insp["layer_start"] is not None else insp["min_layer"]
        hi = insp["layer_end"] if insp["layer_end"] is not None else insp["max_layer"]
        if lo is not None and hi is not None:
            lo = max(1, int(lo))
            hi = int(hi)
            if max_layer_bound > 0:
                hi = min(hi, max_layer_bound)
            if 1 <= lo <= hi:
                cvec_cfg.layers = (lo, hi)


def resolve_cvec_config(
    cfg: dict,
    args: list[str] | None = None,
    env=None,
    cli_overrides=None,
    repo_root: Path | None = None,
) -> ControlVectorConfig:
    """Resolve ControlVectorConfig, auto-discovering local 2560d/2048d preset GGUF when enabled with preset='auto' and empty path."""
    cvec_cfg = ControlVectorConfig.from_dict(cfg.get("control_vector"), cli_overrides=cli_overrides)
    merged_env = dict(os.environ)
    if isinstance(cfg.get("env"), dict):
        merged_env.update({str(k): str(v) for k, v in cfg["env"].items()})
    if isinstance(env, dict):
        merged_env.update({str(k): str(v) for k, v in env.items()})
    if is_kill_switched(merged_env):
        return cvec_cfg

    eff_args = list(args) if args is not None else list(cfg.get("args") or [])
    if "--control-vector" in eff_args or "--control-vector-scaled" in eff_args:
        return cvec_cfg

    cwd = Path(cfg.get("cwd") or ".")
    ov = cli_overrides if isinstance(cli_overrides, dict) else {}
    cli_has_layers = ov.get("layers") is not None
    fam_bound = 0
    layers_auto_replaced = False

    if cvec_cfg.enabled and not cvec_cfg.path and cvec_cfg.preset == "auto":
        fam_id, is_abl = infer_cvec_family_from_cfg(cfg, eff_args)
        if is_abl:
            raise ValueError("Control Vector preset (auto) is disabled for abliterated model packs; specify --cvec-path explicitly")
        if fam_id is None:
            raise ValueError("Control Vector preset (auto) requires a verified model pack (5120d X, 3072d M5, 2560d H/N/L, or 2048d F/F-loop/S); specify --cvec-path explicitly")
        fam = CVEC_FAMILIES[fam_id]
        fam_bound = fam["n_layers"] - 1
        pack_raw = _get_arg_flag(eff_args, "--pack-dir") or _get_arg_flag(eff_args, "--pack")
        pack_dir = (Path(pack_raw) if os.path.isabs(pack_raw) else (cwd / pack_raw)) if pack_raw else None
        if not cli_has_layers and (not cvec_cfg.explicit_layers or cvec_cfg.layers[1] >= fam["n_layers"]):
            cvec_cfg.layers = fam["layers"]
            layers_auto_replaced = True
        found = find_local_default_cvec_gguf(
            pack_dir,
            cwd,
            repo_root,
            expected_dim=fam["dim"],
            n_layers=fam["n_layers"],
            default_layers=fam["layers"],
        )
        if not found:
            raise ValueError(
                f"Control Vector preset (auto) could not find a matching {fam['dim']}d "
                f"[L{fam['layers'][0]}..{fam['layers'][1]}] .gguf in models/control_vectors/ (or specify --cvec-path)"
            )
        cvec_cfg.path = found

    if cvec_cfg.path:
        gguf_path = Path(cvec_cfg.path) if os.path.isabs(cvec_cfg.path) else (cwd / cvec_cfg.path)
        if cvec_cfg.enabled and gguf_path.is_file():
            fam_chk, _ = infer_cvec_family_from_cfg(cfg, eff_args)
            if fam_chk in CVEC_FAMILIES:
                fam_spec = CVEC_FAMILIES[fam_chk]
                fam_bound = fam_bound or (fam_spec["n_layers"] - 1)
                insp = inspect_cvec_gguf_header(gguf_path)
                if not insp.get("ok"):
                    raise ValueError(f"invalid Control Vector GGUF {gguf_path.name}: {insp.get('error')}")
                if int(insp.get("dim", 0)) != int(fam_spec["dim"]):
                    raise ValueError(
                        f"Control Vector GGUF dimension mismatch for {fam_chk}: "
                        f"got {insp.get('dim')}d, expected {fam_spec['dim']}d ({gguf_path.name})"
                    )
        _apply_selfcalib_gguf_metadata(
            cvec_cfg,
            gguf_path,
            max_layer_bound=fam_bound,
            allow_override_layers=(layers_auto_replaced and not cli_has_layers),
        )
    return cvec_cfg


def control_vector_args(
    cfg: dict,
    args: list[str],
    env=None,
    cli_overrides=None,
    repo_root: Path | None = None,
    resolved_cvec: ControlVectorConfig | None = None,
) -> list[str]:
    """Expand `control_vector` config/CLI hooks into engine flags without overriding explicit args.

    Respects Layer-1 Kill-Switch (ARCHI_CVEC_ENABLE=0): when active,
    returns `args` unchanged and never appends `--control-vector*` flags.
    """
    merged_env = dict(os.environ)
    if isinstance(cfg.get("env"), dict):
        merged_env.update({str(k): str(v) for k, v in cfg["env"].items()})
    if isinstance(env, dict):
        merged_env.update({str(k): str(v) for k, v in env.items()})
    if is_kill_switched(merged_env):
        return list(args)

    cvec_cfg = resolved_cvec if isinstance(resolved_cvec, ControlVectorConfig) else resolve_cvec_config(
        cfg, args=args, env=env, cli_overrides=cli_overrides, repo_root=repo_root
    )
    if not cvec_cfg.path:
        return list(args)
    if "--control-vector" in args or "--control-vector-scaled" in args:
        return list(args)

    here = cfg.get("cwd") or "."
    resolved = cvec_cfg.path if os.path.isabs(cvec_cfg.path) else os.path.join(here, cvec_cfg.path)
    out = list(args)
    # Load with unit base scale (1.0) so per-request `cvec_scale` controls exact alpha cleanly.
    out.extend(["--control-vector-scaled", f"{resolved}:1.0"])
    if "--control-vector-layer-range" not in out:
        out.extend(["--control-vector-layer-range", str(cvec_cfg.layers[0]), str(cvec_cfg.layers[1])])
    if "--cvec-mode" not in out:
        out.extend(["--cvec-mode", cvec_cfg.mode])
    if "--cvec-dir" not in out:
        out.extend(["--cvec-dir", cvec_cfg.dir])
    # Project mode: the engine derives the second-axis device scale from the GGUF ratio, so no explicit
    # --cvec-scale2 is passed (request multipliers then never double-scale).
    if (
        cvec_cfg.mode == "add"
        and cvec_cfg.rank == 2
        and cvec_cfg.explicit_scale2
        and cvec_cfg.default_scale2 not in (None, 0.0)
        and "--cvec-scale2" not in out
    ):
        out.extend(["--cvec-scale2", "1.0"])
    return out


def _extract_req_cvec(req):
    """Extract per-request R2 fields from top-level or extra_body.

    Returns (has_override, enabled_opt, scale_opt, scale2_opt).
    """
    if not isinstance(req, dict):
        return False, None, None, None
    eb = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}

    def _get(key):
        if key in req and req[key] is not None:
            return req[key], True
        if key in eb and eb[key] is not None:
            return eb[key], True
        return None, False

    has_ov = False
    enabled_opt = None
    scale_opt = None
    scale2_opt = None

    cv_val, cv_has = _get("control_vector")
    if cv_has:
        has_ov = True
        if isinstance(cv_val, dict):
            if "enabled" in cv_val and cv_val["enabled"] is not None:
                enabled_opt = _parse_bool_flag(cv_val["enabled"], "control_vector.enabled")
            if "scale" in cv_val and cv_val["scale"] is not None:
                scale_opt = _parse_finite_float(cv_val["scale"], "control_vector.scale")
            elif "cvec_scale" in cv_val and cv_val["cvec_scale"] is not None:
                scale_opt = _parse_finite_float(cv_val["cvec_scale"], "control_vector.cvec_scale")
            if "scale2" in cv_val and cv_val["scale2"] is not None:
                scale2_opt = _parse_finite_float(cv_val["scale2"], "control_vector.scale2")
            elif "cvec_scale2" in cv_val and cv_val["cvec_scale2"] is not None:
                scale2_opt = _parse_finite_float(cv_val["cvec_scale2"], "control_vector.cvec_scale2")
        else:
            enabled_opt = _parse_bool_flag(cv_val, "control_vector")

    esp_val, esp_has = _get("experimental_speed_projection")
    if esp_has:
        has_ov = True
        enabled_opt = _parse_bool_flag(esp_val, "experimental_speed_projection")

    sc_val, sc_has = _get("cvec_scale")
    if sc_has:
        has_ov = True
        scale_opt = _parse_finite_float(sc_val, "cvec_scale")

    sc2_val, sc2_has = _get("cvec_scale2")
    if sc2_has:
        has_ov = True
        scale2_opt = _parse_finite_float(sc2_val, "cvec_scale2")

    return has_ov, enabled_opt, scale_opt, scale2_opt


class ControlVectorManager:
    """Thread-safe controller for per-request R2 Control Vector resolution and /metrics reporting."""

    def __init__(self, cfg=None, engine_env=None):
        self.cfg = cfg if isinstance(cfg, ControlVectorConfig) else ControlVectorConfig.from_dict(cfg)
        self._engine_env = dict(engine_env) if isinstance(engine_env, dict) else {}
        self._mu = threading.Lock()
        self._rt_override_active = False
        self._rt_enabled = None
        self._rt_scale = None
        self._rt_scale2 = None
        self._stats = {
            "requests_steered": 0,
            "requests_overridden": 0,
            "requests_ignored_unloaded": 0,
        }

    def _merged_env(self, env=None):
        if env is not None:
            return env
        if not self._engine_env:
            return os.environ
        m = dict(os.environ)
        m.update(self._engine_env)
        return m

    def kill_switched(self, env=None) -> bool:
        return is_kill_switched(self._merged_env(env))

    # ---- runtime (dynamic) state -------------------------------------------------------------
    def _rt_snapshot(self):
        with self._mu:
            return self._rt_override_active, self._rt_enabled, self._rt_scale, self._rt_scale2

    def _default_on(self) -> bool:
        return self.cfg.enabled or (not self.cfg.path and not self.cfg.explicit_enabled)

    def _effective(self, source):
        """Resolve (enabled, scale1, scale2_or_None) from a (enabled_opt, scale_opt, scale2_opt) source.

        scale2 None means "linked": the second axis follows scale1 (times the device base).
        """
        enabled_opt, scale_opt, scale2_opt = source
        if enabled_opt is False:
            return False, 0.0, None
        if scale_opt is not None:
            s1 = scale_opt
        elif enabled_opt is True:
            s1 = self.cfg.default_scale if self.cfg.default_scale != 0.0 else 1.0
        else:
            s1 = self.cfg.default_scale if self.cfg.enabled else 0.0
        s2 = scale2_opt if scale2_opt is not None else self.cfg.default_scale2
        return True, float(s1), (None if s2 is None else float(s2))

    def _effective_rank(self, info) -> int:
        return max(_parse_info_rank(info.get("cvec")), int(self.cfg.rank or 1))

    def _is_rank2(self, info) -> bool:
        return self._effective_rank(info) >= 2

    def _plan(self, s1: float, s2, rank2: bool):
        """Return (mul2_or_None, device_s2). mul2 None -> linked (cvec_scale2 omitted from the GEN line)."""
        base = self.cfg.device_base_scale2
        if s2 is None or not rank2 or abs(base) <= 1e-12:
            return None, float(s1) * base
        mul2 = compute_device_scale2_multiplier(s2, base)
        if abs(mul2 - s1) > 1e-6 or (s1 == 0.0 and s2 != 0.0):
            return mul2, float(s2)
        return None, float(s1) * base

    def resolve_request(self, req, engine_info=None, internal_keepwarm: bool = False, env=None):
        """Return dict of GEN keys (`cvec`, `cvec_scale`, optionally `cvec_scale2`), or None when engine has no cvec loaded.

        Priority: kill-switch > per-request override > /v1/internal/cvec runtime setting > startup config.
        When cvec is NOT loaded (default production config) or kill-switched, returns None so the
        GEN IPC line remains byte-identical to baseline and never raises HTTP 400 on client opt-in.
        The second axis is only emitted when it is set independently of the first (linked requests keep
        the legacy two-key line).
        """
        info = engine_info if isinstance(engine_info, dict) else {}
        loaded = bool(info.get("cvec_loaded", 0))
        ks = self.kill_switched(env)

        if internal_keepwarm:
            if loaded and not ks:
                return {"cvec": 0, "cvec_scale": 0.0}
            return None

        has_ov, enabled_opt, scale_opt, scale2_opt = _extract_req_cvec(req)

        if ks or not loaded:
            wants_on = (
                (enabled_opt is True)
                or (scale_opt is not None and scale_opt != 0.0)
                or (scale2_opt is not None and scale2_opt != 0.0)
            )
            if wants_on:
                with self._mu:
                    self._stats["requests_ignored_unloaded"] += 1
                reason = "kill-switch active" if ks else "no control vector loaded"
                print(
                    f"[architec] control_vector request ignored safely ({reason})",
                    file=sys.stderr,
                    flush=True,
                )
            return None

        rt_active, rt_enabled, rt_scale, rt_scale2 = self._rt_snapshot()
        if has_ov:
            with self._mu:
                self._stats["requests_overridden"] += 1
            on, eff_s1, eff_s2 = self._effective((enabled_opt, scale_opt, scale2_opt))
        elif rt_active:
            on, eff_s1, eff_s2 = self._effective((rt_enabled, rt_scale, rt_scale2))
            if rt_enabled is None and rt_scale is None and rt_scale2 is None:
                on, eff_s1, eff_s2 = False, 0.0, None
            elif rt_enabled is None and rt_scale is None:
                eff_s1 = (self.cfg.default_scale if self.cfg.default_scale != 0.0 else 1.0) if self._default_on() else 0.0
        else:
            # No API override: follow config/CLI default (default OFF unless enabled=True or
            # manual CLI --control-vector* was supplied without an explicit control_vector.enabled).
            default_on = self._default_on()
            eff_s1 = (self.cfg.default_scale if self.cfg.default_scale != 0.0 else 1.0) if default_on else 0.0
            eff_s2 = self.cfg.default_scale2 if (default_on and self.cfg.default_scale2 is not None) else None
            on = default_on
        if not on:
            return {"cvec": 0, "cvec_scale": 0.0}

        mul2, _dev_s2 = self._plan(eff_s1, eff_s2, self._is_rank2(info))
        if mul2 is None:
            if eff_s1 != 0.0:
                with self._mu:
                    self._stats["requests_steered"] += 1
                return {"cvec": 1, "cvec_scale": float(eff_s1)}
            return {"cvec": 0, "cvec_scale": 0.0}
        if eff_s1 == 0.0 and mul2 == 0.0:
            return {"cvec": 0, "cvec_scale": 0.0}
        with self._mu:
            self._stats["requests_steered"] += 1
        return {"cvec": 1, "cvec_scale": float(eff_s1), "cvec_scale2": float(mul2)}

    def update_runtime(self, payload, engine_info=None, env=None) -> dict:
        """Apply a `POST /v1/internal/cvec` body to the runtime override state and return the new status.

        Accepted keys: reset, enabled, scale|cvec_scale, scale2|cvec_scale2 (number, null or "auto" = linked).
        A body that sets `scale` without `scale2` returns the second axis to linked mode.
        """
        if not isinstance(payload, dict):
            raise ValueError("cvec update body must be a JSON object")
        if payload.get("reset"):
            with self._mu:
                self._rt_override_active = False
                self._rt_enabled = None
                self._rt_scale = None
                self._rt_scale2 = None
            return self.status(engine_info, env)

        def _first(*keys):
            for k in keys:
                if k in payload:
                    return payload[k], True
            return None, False

        en_v, en_has = _first("enabled")
        sc_v, sc_has = _first("scale", "cvec_scale")
        s2_v, s2_has = _first("scale2", "cvec_scale2")
        if not (en_has or sc_has or s2_has):
            raise ValueError('cvec update needs at least one of "reset", "enabled", "scale", "scale2"')
        new_en = new_sc = new_s2 = None
        if en_has and en_v is not None:
            new_en = _parse_bool_flag(en_v, "enabled")
        if sc_has and sc_v is not None:
            new_sc = _parse_finite_float(sc_v, "scale")
        if s2_has and s2_v is not None and not (isinstance(s2_v, str) and s2_v.strip().lower() == "auto"):
            new_s2 = _parse_finite_float(s2_v, "scale2")
        with self._mu:
            if en_has:
                self._rt_enabled = new_en
            if sc_has:
                self._rt_scale = new_sc
                if not s2_has:
                    self._rt_scale2 = None
            if s2_has:
                self._rt_scale2 = new_s2
            self._rt_override_active = True
        return self.status(engine_info, env)

    def status(self, engine_info=None, env=None) -> dict:
        """`GET /v1/internal/cvec`: metrics plus the current effective scales."""
        out = self.metrics(engine_info, env)
        out["override_active"] = out["runtime_override"]["active"]
        out["scale"] = out["effective_scale"]
        out["scale2"] = out["effective_scale2"]
        return out

    def metrics(self, engine_info=None, env=None) -> dict:
        """Build the `/metrics` `runtime_control.control_vector` object."""
        info = engine_info if isinstance(engine_info, dict) else {}
        ks = self.kill_switched(env)
        loaded = bool(info.get("cvec_loaded", 0)) and not ks
        info_mode, info_layers = _parse_info_summary(info.get("cvec"))
        rank2 = self._is_rank2(info)
        rt_active, rt_enabled, rt_scale, rt_scale2 = self._rt_snapshot()
        if rt_active:
            on, eff_s1, eff_s2 = self._effective((rt_enabled, rt_scale, rt_scale2))
            if rt_enabled is None and rt_scale is None and rt_scale2 is None:
                on, eff_s1, eff_s2 = False, 0.0, None
            elif rt_enabled is None and rt_scale is None:
                eff_s1 = (self.cfg.default_scale if self.cfg.default_scale != 0.0 else 1.0) if self._default_on() else 0.0
        else:
            on = self._default_on()
            eff_s1 = (self.cfg.default_scale if self.cfg.default_scale != 0.0 else 1.0) if on else 0.0
            eff_s2 = self.cfg.default_scale2 if on else None
        if not (loaded and on) or ks:
            eff_s1, eff_s2_val = 0.0, (0.0 if rank2 else None)
        elif rank2:
            eff_s2_val = float(eff_s2) if eff_s2 is not None else float(eff_s1) * self.cfg.device_base_scale2
        else:
            eff_s2_val = None
        mode = info_mode or self.cfg.mode
        layers = info_layers if info_layers else (list(self.cfg.layers) if (loaded or self.cfg.path) else [])
        default_on = loaded and (self.cfg.enabled or (not self.cfg.path and not self.cfg.explicit_enabled))
        with self._mu:
            st = dict(self._stats)
        return {
            "enabled": bool(default_on and not ks),
            "loaded": loaded,
            "kill_switch": ks,
            "preset": self.cfg.preset,
            "mode": mode,
            "dir": self.cfg.dir,
            "layers": layers,
            "default_scale": float(self.cfg.default_scale if (loaded or self.cfg.path or self.cfg.enabled) else 0.0),
            "summary": str(info.get("cvec") or "0") if loaded else "0",
            "rank": self._effective_rank(info),
            "scale2_ratio": float(self.cfg.scale2_ratio),
            "scale3_ratio": float(self.cfg.scale3_ratio),
            "scale4_ratio": float(self.cfg.scale4_ratio),
            "scale5_ratio": float(self.cfg.scale5_ratio),
            "scale6_ratio": float(self.cfg.scale6_ratio),
            "default_scale2": self.cfg.default_scale2,
            "effective_scale": float(eff_s1),
            "effective_scale2": eff_s2_val,
            "basis_type": self.cfg.basis_type,
            "runtime_override": {
                "active": bool(rt_active),
                "enabled": rt_enabled,
                "scale": rt_scale,
                "scale2": rt_scale2,
            },
            "requests_steered": st["requests_steered"],
            "requests_overridden": st["requests_overridden"],
            "requests_ignored_unloaded": st["requests_ignored_unloaded"],
        }
