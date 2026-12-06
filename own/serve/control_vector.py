# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Runtime Control Vector manager (Phase 27 / R2: 41-layer HC orthogonal projection, default OFF).

Provides 3-layer control priority:
  1) Environment Kill-Switch (STRATA_CVEC_ENABLE=0 / ARCHI_CVEC_ENABLE=0)
  2) Per-request API override (experimental_speed_projection / cvec_scale / control_vector)
  3) CLI / JSON default config (strictly OFF by default)

Zero external dependencies (Python standard library only). No real control-vector GGUF files
are bundled with the repository or release artifacts.
"""
import math
import os
import sys
import threading


def is_kill_switched(env=None) -> bool:
    """Layer-1 kill-switch: STRATA_CVEC_ENABLE=0|false|off|no or ARCHI_CVEC_ENABLE=0|..."""
    src = os.environ if env is None else env
    for key in ("STRATA_CVEC_ENABLE", "ARCHI_CVEC_ENABLE"):
        v = src.get(key)
        if v is not None and str(v).strip().lower() in ("0", "false", "off", "no"):
            return True
    return False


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
    ):
        self.enabled = bool(enabled)
        self.path = str(path or "").strip()
        self.mode = _parse_mode(mode)
        self.dir = _parse_dir(dir_mode)
        self.layers = _parse_layers(layers)
        self.default_scale = _parse_finite_float(default_scale, "control_vector.default_scale")
        self.explicit_enabled = bool(explicit_enabled)

    @classmethod
    def from_dict(cls, raw, cli_overrides=None):
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f'"control_vector" config must be an object, not {type(raw).__name__}')
        ov = cli_overrides if isinstance(cli_overrides, dict) else {}

        explicit_enabled = ("enabled" in raw) or (ov.get("enabled") is not None)
        enabled = _parse_bool_flag(raw.get("enabled", False), "control_vector.enabled")
        path = str(raw.get("path", "") or "").strip()
        mode = raw.get("mode", "project")
        dir_mode = raw.get("dir", "per-layer")
        layers = raw.get("layers", [4, 44])
        default_scale = raw.get("default_scale", 1.0)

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

        return cls(
            enabled=enabled,
            path=path,
            mode=mode,
            dir_mode=dir_mode,
            layers=layers,
            default_scale=default_scale,
            explicit_enabled=explicit_enabled,
        )


def control_vector_args(cfg: dict, args: list[str], env=None, cli_overrides=None) -> list[str]:
    """Expand `control_vector` config/CLI hooks into engine flags without overriding explicit args.

    Respects Layer-1 Kill-Switch (STRATA_CVEC_ENABLE=0 / ARCHI_CVEC_ENABLE=0): when active,
    returns `args` unchanged and never appends `--control-vector*` flags.
    """
    merged_env = dict(os.environ)
    if isinstance(cfg.get("env"), dict):
        merged_env.update({str(k): str(v) for k, v in cfg["env"].items()})
    if isinstance(env, dict):
        merged_env.update({str(k): str(v) for k, v in env.items()})
    if is_kill_switched(merged_env):
        return list(args)

    cvec_cfg = ControlVectorConfig.from_dict(cfg.get("control_vector"), cli_overrides=cli_overrides)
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
    return out


def _extract_req_cvec(req):
    """Extract per-request R2 fields from top-level or extra_body.

    Returns (has_override, enabled_opt, scale_opt).
    """
    if not isinstance(req, dict):
        return False, None, None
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

    return has_ov, enabled_opt, scale_opt


class ControlVectorManager:
    """Thread-safe controller for per-request R2 Control Vector resolution and /metrics reporting."""

    def __init__(self, cfg=None, engine_env=None):
        self.cfg = cfg if isinstance(cfg, ControlVectorConfig) else ControlVectorConfig.from_dict(cfg)
        self._engine_env = dict(engine_env) if isinstance(engine_env, dict) else {}
        self._mu = threading.Lock()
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

    def resolve_request(self, req, engine_info=None, internal_keepwarm: bool = False, env=None):
        """Return dict of GEN keys (`cvec`, `cvec_scale`), or None when engine has no cvec loaded.

        When cvec is NOT loaded (default production config) or kill-switched, returns None so the
        GEN IPC line remains byte-identical to baseline and never raises HTTP 400 on client opt-in.
        """
        info = engine_info if isinstance(engine_info, dict) else {}
        loaded = bool(info.get("cvec_loaded", 0))
        ks = self.kill_switched(env)

        if internal_keepwarm:
            if loaded and not ks:
                return {"cvec": 0, "cvec_scale": 0.0}
            return None

        has_ov, enabled_opt, scale_opt = _extract_req_cvec(req)

        if ks or not loaded:
            wants_on = (enabled_opt is True) or (scale_opt is not None and scale_opt != 0.0)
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

        if has_ov:
            with self._mu:
                self._stats["requests_overridden"] += 1

        # Determine effective scale under 3-layer priority (Kill-Switch > API > CLI/JSON default)
        if has_ov:
            if enabled_opt is False:
                eff_scale = 0.0
            elif scale_opt is not None:
                eff_scale = scale_opt
            elif enabled_opt is True:
                eff_scale = self.cfg.default_scale if self.cfg.default_scale != 0.0 else 1.0
            else:
                eff_scale = self.cfg.default_scale if self.cfg.enabled else 0.0
        else:
            # No API override: follow config/CLI default (default OFF unless enabled=True or
            # manual CLI --control-vector* was supplied without an explicit control_vector.enabled).
            default_on = self.cfg.enabled or (not self.cfg.path and not self.cfg.explicit_enabled)
            eff_scale = (self.cfg.default_scale if self.cfg.default_scale != 0.0 else 1.0) if default_on else 0.0

        if eff_scale != 0.0:
            with self._mu:
                self._stats["requests_steered"] += 1
            return {"cvec": 1, "cvec_scale": float(eff_scale)}
        return {"cvec": 0, "cvec_scale": 0.0}

    def metrics(self, engine_info=None, env=None) -> dict:
        """Build the `/metrics` `runtime_control.control_vector` object."""
        info = engine_info if isinstance(engine_info, dict) else {}
        ks = self.kill_switched(env)
        loaded = bool(info.get("cvec_loaded", 0)) and not ks
        info_mode, info_layers = _parse_info_summary(info.get("cvec"))
        mode = info_mode or self.cfg.mode
        layers = info_layers if info_layers else (list(self.cfg.layers) if (loaded or self.cfg.path) else [])
        default_on = loaded and (self.cfg.enabled or (not self.cfg.path and not self.cfg.explicit_enabled))
        with self._mu:
            st = dict(self._stats)
        return {
            "enabled": bool(default_on and not ks),
            "loaded": loaded,
            "kill_switch": ks,
            "mode": mode,
            "dir": self.cfg.dir,
            "layers": layers,
            "default_scale": float(self.cfg.default_scale if (loaded or self.cfg.path or self.cfg.enabled) else 0.0),
            "summary": str(info.get("cvec") or "0") if loaded else "0",
            "requests_steered": st["requests_steered"],
            "requests_overridden": st["requests_overridden"],
            "requests_ignored_unloaded": st["requests_ignored_unloaded"],
        }
