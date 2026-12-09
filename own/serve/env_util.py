# Origin: own (ArcHitecture)
# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-License-Identifier: MIT
"""Canonical ARCHI_* environment lookup with hidden legacy STRATA_* fallback."""

from __future__ import annotations

import os
from typing import Mapping, Optional

_DISABLE_TOKENS = frozenset({"0", "false", "off", "no"})


def _key_pair(name: str) -> tuple[str, Optional[str]]:
    """Return (canonical_key, legacy_fallback_key_or_None)."""
    if name.startswith("ARCHI_"):
        return name, "STRATA_" + name[6:]
    if name.startswith("STRATA_"):
        return "ARCHI_" + name[7:], name
    return name, None


def get_env(name: str, env: Optional[Mapping[str, str]] = None, default: Optional[str] = None) -> Optional[str]:
    """Read an environment variable with ARCHI_* precedence over legacy STRATA_*.

    When `env` is supplied (e.g. per-config engine env), `ARCHI_*` in `env` or
    `os.environ` always takes precedence over legacy `STRATA_*`. Specifically:
      1. `env[ARCHI_*]` if `env` is given and contains it
      2. `os.environ[ARCHI_*]` if `env` is None (or `check_process=True` via `get_env_layered`)
      3. `env[STRATA_*]` / `os.environ[STRATA_*]` as hidden fallback
    """
    src = os.environ if env is None else env
    canon, legacy = _key_pair(name)
    if canon in src and src[canon] is not None:
        return str(src[canon])
    if legacy is not None and legacy in src and src[legacy] is not None:
        return str(src[legacy])
    return default


def get_env_layered(name: str, *mappings: Optional[Mapping[str, str]], default: Optional[str] = None) -> Optional[str]:
    """Check canonical ARCHI_* across all mappings in priority order, then legacy STRATA_*."""
    canon, legacy = _key_pair(name)
    for m in mappings:
        if m is not None and canon in m and m[canon] is not None:
            return str(m[canon])
    if legacy is not None:
        for m in mappings:
            if m is not None and legacy in m and m[legacy] is not None:
                return str(m[legacy])
    return default


def is_env_disabled(name: str, env: Optional[Mapping[str, str]] = None) -> bool:
    """True when canonical ARCHI_* (or the hidden legacy STRATA_* fallback, if ARCHI_* is unset) is 0/false/off/no.

    Single scope: reads `env` when given, otherwise the process environment.
    Within that scope ARCHI_* wins over STRATA_* (ARCHI_*=1 with STRATA_*=0 is NOT disabled).
    """
    val = get_env(name, env)
    if val is None:
        return False
    return str(val).strip().lower() in _DISABLE_TOKENS
