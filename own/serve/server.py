# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Minimal OpenAI-compatible :8080 server: /v1/chat/completions (SSE, tools, vision), /metrics, /health, keepwarm."""
import argparse
import collections
import hmac
import json
import math
import os
import struct
import sys
import threading
import time
import uuid
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__ in (None, ""):                       # allow `python own/serve/server.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "own.serve"

from . import chat_codec as cc
from . import control_vector as cv
from . import conversations as conv
from . import ds41_codec as ds41
from . import lang_guard as lg
from . import m5_codec as m5
from . import radical_fold as rf
from . import structured_output as so
from ..mg import (
    DEFAULT_MG_REASONING_EFFORT,
    DEFAULT_MG_SAMPLING,
    MgBpeTokenizer,
    MgStreamParser,
    render_mg_chat_prompt,
)
from ..mg import mg_engine_ipc as mg_ipc
from ..mg import mg_profiles as mg_prof
from .engine_ipc import EngineDied, EngineStarting, ArchitecEngine
from .env_util import get_env_layered
from .vision_ipc import ResidentVision, VisionUnavailableError, _scrub_unlink
from .winjob import KeepAwake, WinJob, disable_console_quick_edit

REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"


def conversation_save_args(cfg: dict, args: list[str]) -> list[str]:
    """Expand `conversation_save*` config hooks into engine CLI flags without overriding explicit args."""
    folder = cfg.get("conversation_save")
    if not isinstance(folder, str) or not folder.strip() or "--conversation-save" in args:
        return args
    args = list(args) + ["--conversation-save", folder]
    compress = cfg.get("conversation_save_compress")
    if compress is not None and not isinstance(compress, bool):
        raise ValueError(f'"conversation_save_compress" must be true or false, not {compress!r}')
    if compress and "--conversation-save-compress" not in args:
        args.append("--conversation-save-compress")
    for key in ("conversation_save_checkpoints", "conversation_save_mib", "conversation_save_hours"):
        v = cfg.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f'"{key}" must be a whole number >= 0, not {v!r}')
        flag = "--" + key.replace("_", "-")
        if flag not in args:
            args.extend([flag, str(v)])
    return args


def _profile_shape(path: str):
    """Return (n_layers, n_expert) from a `STRP` v1 expert profile header, or None if invalid/missing."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            size = os.fstat(f.fileno()).st_size
    except OSError:
        return None
    if len(head) < 24 or head[:4] != b"STRP":
        return None
    ver, nl, ne, _slots, n = struct.unpack("<5I", head[4:])
    return (nl, ne) if ver == 1 and size >= 24 + 4 * n else None


def learned_profile_args(cfg: dict, args: list[str]) -> list[str]:
    """Expand `expert_profile_save*` hooks and auto-select the learned profile when its STRP shape matches."""
    save = cfg.get("expert_profile_save")
    if not isinstance(save, str) or not save.strip() or "--expert-profile-save" in args:
        return args
    args = list(args) + ["--expert-profile-save", save]
    every = cfg.get("expert_profile_save_every")
    if isinstance(every, (int, float)) and not isinstance(every, bool) and every >= 0:
        args.extend(["--expert-profile-save-every", str(every)])
    if "--expert-profile" in args[:-1]:
        i = args.index("--expert-profile") + 1
        here = cfg.get("cwd") or "."
        learned = _profile_shape(save if os.path.isabs(save) else os.path.join(here, save))
        base = _profile_shape(args[i] if os.path.isabs(args[i]) else os.path.join(here, args[i]))
        if learned is not None and learned == base:
            args[i] = save
    return args


_EPHEMERAL_VALUE_FLAGS = (
    "--conversation-save",
    "--conversation-save-checkpoints",
    "--conversation-save-mib",
    "--conversation-save-hours",
    "--expert-profile-save",
    "--expert-profile-save-every",
    "--routing-out",
    "--trace-jsonl",
)
_EPHEMERAL_STANDALONE_FLAGS = ("--conversation-save-compress", "--no-ephemeral")


def set_or_replace_arg(args: list[str], flag: str, value: str) -> list[str]:
    """Replace `[flag, old]` (or `flag=old`) in `args`, or append `[flag, value]` when absent."""
    out, replaced, i = [], False, 0
    eq_prefix = flag + "="
    while i < len(args):
        tok = str(args[i])
        if tok == flag:
            if not replaced:
                out.extend([flag, str(value)])
                replaced = True
            i += 2 if i + 1 < len(args) else 1
            continue
        if tok.startswith(eq_prefix):
            if not replaced:
                out.extend([flag, str(value)])
                replaced = True
            i += 1
            continue
        out.append(tok)
        i += 1
    if not replaced:
        out.extend([flag, str(value)])
    return out


def _parse_bool_token(v, name="ephemeral"):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if not s:
            return None
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
    raise ValueError(f'"{name}" must be a boolean, not {v!r}')


def resolve_ephemeral(cli=None, cfg=None, env=None) -> bool:
    """CLI --ephemeral/--no-ephemeral > config \"ephemeral\" > ARCHI_EPHEMERAL > engine args --ephemeral > False."""
    cfg = cfg or {}
    b_cli = _parse_bool_token(cli, "--ephemeral")
    if b_cli is not None:
        return b_cli
    b_cfg = _parse_bool_token(cfg.get("ephemeral"), "ephemeral")
    if b_cfg is not None:
        return b_cfg
    senv = os.environ if env is None else env
    cfg_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else None
    b_env = _parse_bool_token(get_env_layered("ARCHI_EPHEMERAL", senv, cfg_env), "ARCHI_EPHEMERAL")
    if b_env is not None:
        return b_env
    arg_state = None
    for tok in (cfg.get("args") or ()):
        if tok == "--ephemeral":
            arg_state = True
        elif tok == "--no-ephemeral":
            arg_state = False
    return bool(arg_state)


def scrub_ephemeral_engine_args(args: list[str]) -> list[str]:
    """Strip all disk-persistence flags from engine CLI args and ensure `--ephemeral` is present."""
    out, i = [], 0
    val_eq = tuple(f + "=" for f in _EPHEMERAL_VALUE_FLAGS)
    while i < len(args):
        tok = str(args[i])
        if tok in _EPHEMERAL_VALUE_FLAGS:
            i += 2 if i + 1 < len(args) else 1
            continue
        if tok.startswith(val_eq) or tok in _EPHEMERAL_STANDALONE_FLAGS:
            i += 1
            continue
        out.append(tok)
        i += 1
    if "--ephemeral" not in out:
        out.append("--ephemeral")
    return out


class FifoLock:
    """Fair lock: Vision encode + engine.generate run under one ticket, in arrival order."""

    def __init__(self):
        self.cv, self.next_t, self.serving, self.waiting = threading.Condition(), 0, 0, 0

    def acquire(self, blocking=True):
        with self.cv:
            if not blocking and self.next_t != self.serving:
                return False
            t, self.next_t = self.next_t, self.next_t + 1
            self.waiting += 1
            while self.serving != t:
                self.cv.wait()
            self.waiting -= 1
            return True

    def release(self):
        with self.cv:
            self.serving += 1
            self.cv.notify_all()

    def busy(self):
        return self.next_t != self.serving


class MockEngine:
    """--engine mock: no child process; answers 'OK'."""

    def __init__(self, tok, ctx=8192, bias_ctx=False, bias_think_lite=False):
        self.tok, self.max_context, self.known_ctx, self.can_stop = tok, ctx, ctx, True
        self.info = {"version": "mock", "expert_slots": 0, "spec_window": "mock", "rt_ctl": 1, "bias_def": 1}
        if bias_ctx:
            self.info["bias_ctx"] = 1
        if bias_think_lite:
            self.info["bias_think_lite"] = 1
        self.ready, self.error = threading.Event(), None
        self.ready.set()
        self.progress = self.progress_total = self.reused = 0
        self.progress_ms = self.prefill_tok_s_mean = 0.0
        self.last = {}
        self.last_sampling = {}
        self.bias_defs = {}
        self.bias_meta = {}
        self.bias_ctx = None

    def alive(self):
        return True

    def define_bias_group(self, name, penalty, id_ranges):
        self.bias_defs[name] = (float(penalty), id_ranges)
        return "OK bias_def %s 0" % name

    def define_bias_meta(self, think_end=-1, fence="-", bt1="-", bt2="-", think_start=None, ends_ja=None):
        self.bias_meta = {"think_end": int(think_end), "fence": fence, "bt1": bt1, "bt2": bt2}
        if think_start is not None:
            self.bias_meta["think_start"] = int(think_start)
        if ends_ja is not None:
            self.bias_meta["ends_ja"] = ends_ja
        return "OK bias_meta"

    def define_bias_ctx(self, penalty, ranges):
        self.bias_ctx = (float(penalty), ranges)
        return "OK bias_ctx"

    def clear_bias_groups(self):
        self.bias_defs.clear()
        self.bias_meta.clear()
        self.bias_ctx = None
        return "OK bias_clear"

    def reset_conv(self):
        self.reset_count = getattr(self, "reset_count", 0) + 1
        return "OK reset restored_l1=0"

    def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
        self.last_sampling = dict(sampling or {})
        self.progress = self.progress_total = len(ids)
        out = self.tok.encode("OK")[:max_new]
        for t in out:
            yield t
        self.last = {"generated": len(out), "prompt_tokens": len(ids), "prompt_ms": 1, "decode_ms": 1, "finish": "stop",
                     "drafts_accepted": 0, "drafts_offered": 0, "reused": 0, "hits": 0, "lookups": 0}

    def close(self):
        pass


class MockVision:
    def encode_all(self, sources):
        return [(None, 4) for _ in sources]

    def combine_embeddings(self, encoded):
        return None

    def release(self, encoded):
        pass

    def stats(self):
        return {"ready": True, "alive": True, "dead": None, "cache_hits": 0, "cache_misses": 0, "cache_size": 0,
                "cache_max": 0, "timeouts": 0, "restarts": 0}

    def shutdown(self):
        pass


def _pct(vals, q):
    if not vals:
        return None
    v = sorted(vals)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


_LEGACY_MODEL_PREFIX, _CANON_MODEL_PREFIX = "xe-strata-", "architec-"


def canonical_model_aliases(model_name):
    """Silent backward-compat ids accepted for `model_name` (never advertised): architec-X <-> xe-strata-X."""
    n = str(model_name or "")
    if n.startswith(_CANON_MODEL_PREFIX):
        return [_LEGACY_MODEL_PREFIX + n[len(_CANON_MODEL_PREFIX):]]
    if n.startswith(_LEGACY_MODEL_PREFIX):
        return [_CANON_MODEL_PREFIX + n[len(_LEGACY_MODEL_PREFIX):]]
    return []


def matches_model_id(requested, served):
    return requested == served or requested in canonical_model_aliases(served)


def resolve_api_key(cli=None, cfg=None, env=None):
    """CLI --api-key > config "api_key" > env ARCHI_API_KEY. Blank/unset -> None (auth OFF)."""
    env = os.environ if env is None else env
    for v in (cli, (cfg or {}).get("api_key"), env.get("ARCHI_API_KEY")):
        if isinstance(v, str) and v.strip():
            return v.strip()
        if v is not None and not isinstance(v, str):
            raise ValueError('"api_key" must be a string')
    return None


def parse_top_nsigma(v, name="top_nsigma"):
    """Validate a Top-n-sigma value: a finite number (bool / NaN / Inf / non-numeric -> ValueError). Returns float or None."""
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError('"%s" must be a number, not a boolean' % name)
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError('"%s" must be a finite number, not %r' % (name, v))
    if not math.isfinite(f):
        raise ValueError('"%s" must be finite, not %r' % (name, v))
    return f


def resolve_default_top_nsigma(cli=None, cfg=None, env=None):
    """CLI --top-nsigma > config "top_nsigma" > env ARCHI_TOP_NSIGMA > ARCH_TOP_NSIGMA > -1.0 (off). <= 0 means off.
    Exception (Kill-Switch): with no CLI value, an env value <= 0 overrides config "top_nsigma" and returns -1.0."""
    cfg = cfg or {}
    senv = os.environ if env is None else env
    cfg_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    cands = [("--top-nsigma", cli), ('"top_nsigma"', cfg.get("top_nsigma"))]
    for key in ("ARCHI_TOP_NSIGMA", "ARCH_TOP_NSIGMA"):
        ev = senv.get(key)
        if ev is None or str(ev).strip() == "":
            ev = cfg_env.get(key)
        cands.append((key, ev if ev is None or str(ev).strip() != "" else None))
    if cli is None:
        # Kill-Switch: an explicit env value <= 0 (e.g. ARCHI_TOP_NSIGMA=-1 / 0) beats config "top_nsigma" (Qwen4 default 1.2).
        for name, v in cands[2:]:
            f = parse_top_nsigma(v, name)
            if f is not None:
                if f <= 0.0:
                    return -1.0
                break
    for name, v in cands:
        f = parse_top_nsigma(v, name)
        if f is not None:
            return f if f > 0.0 else -1.0
    return -1.0


def resolve_request_top_nsigma(req, default=-1.0):
    """Request top-level top_nsigma > extra_body.top_nsigma > the server default. Returns a float (<= 0: off)."""
    v = req.get("top_nsigma")
    if v is None:
        eb = req.get("extra_body")
        if isinstance(eb, dict):
            v = eb.get("top_nsigma")
    f = parse_top_nsigma(v)
    if f is None:
        return default
    return f if f > 0.0 else -1.0


def resolve_default_temperature(cli=None, cfg=None):
    """CLI --default-temperature > config "default_temperature" > None (model/engine auto). Range [0.0, 2.0]."""
    cfg = cfg or {}
    for name, v in (("--default-temperature", cli), ('"default_temperature"', cfg.get("default_temperature"))):
        if v is None:
            continue
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("", "auto", "default", "none"):
                return None
        if isinstance(v, bool):
            raise ValueError(f"{name} must be a number in [0.0, 2.0] or 'auto', not {v!r}")
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a finite number in [0.0, 2.0] or 'auto', not {v!r}")
        if not math.isfinite(f) or f < 0.0 or f > 2.0:
            raise ValueError(f"{name} must be in [0.0, 2.0], not {v!r}")
        return f
    return None


def resolve_default_enable_thinking(cli=None, cfg=None):
    """CLI --default-enable-thinking > config "default_enable_thinking" > None (model template default)."""
    cfg = cfg or {}
    for name, v in (("--default-enable-thinking", cli), ('"default_enable_thinking"', cfg.get("default_enable_thinking"))):
        if v is None:
            continue
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("", "auto", "default", "none"):
                return None
            if s in ("1", "true", "on", "yes"):
                return True
            if s in ("0", "false", "off", "no"):
                return False
        raise ValueError(f"{name} must be boolean or 'auto'/'on'/'off', not {v!r}")
    return None


def resolve_default_reasoning_effort(cli=None, cfg=None):
    """CLI --default-reasoning-effort > config "default_reasoning_effort" > None (model default)."""
    cfg = cfg or {}
    allowed = ("none", "low", "medium", "high", "max")
    for name, v in (("--default-reasoning-effort", cli), ('"default_reasoning_effort"', cfg.get("default_reasoning_effort"))):
        if v is None:
            continue
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("", "auto", "default"):
                return None
            if s in allowed:
                return s
        raise ValueError(f"{name} must be one of 'auto'/'none'/'low'/'medium'/'high'/'max', not {v!r}")
    return None


class Service:
    def model_card(self):
        return {"id": self.model_name, "object": "model", "owned_by": "architecture"}

    def matches_model_id(self, requested):
        return matches_model_id(requested, self.model_name)

    def __init__(self, engine, tok, tmpl, model_name="default", vision=None, keepwarm=0.0, default_max_tokens=4096,
                 reasoning_budget_tokens=0, keep_awake=None, lang_guard_cfg=None, engine_env=None, cvec_cfg=None, conversation_save_dir=None, api_key=None, top_nsigma_default=-1.0, ephemeral=False, protocol=None, default_temperature=None, default_enable_thinking=None, max_think_frac=0.75, default_reasoning_effort=None, m5_behavior_profile=None, m5_clean_system_prompt=None, explicit_max_think_frac=None):
        self.ephemeral = bool(ephemeral)
        self.top_nsigma_default = top_nsigma_default if top_nsigma_default and top_nsigma_default > 0.0 else -1.0
        self.default_temperature = resolve_default_temperature(default_temperature) if default_temperature is not None else None
        self.default_enable_thinking = resolve_default_enable_thinking(default_enable_thinking) if default_enable_thinking is not None else None
        self.default_reasoning_effort = resolve_default_reasoning_effort(default_reasoning_effort) if default_reasoning_effort is not None else None
        self.m5_behavior_profile = m5.resolve_m5_behavior_profile(m5_behavior_profile)
        if m5_clean_system_prompt is None:
            self.m5_clean_system_prompt = (self.m5_behavior_profile == "creative")
        else:
            self.m5_clean_system_prompt = bool(m5_clean_system_prompt)
        self.max_think_frac = float(max_think_frac) if max_think_frac is not None else 0.75
        self._explicit_max_think_frac = bool(explicit_max_think_frac) if explicit_max_think_frac is not None else (max_think_frac is not None)
        self.engine, self.tok, self.tmpl, self.model_name, self.vision = engine, tok, tmpl, model_name, vision
        self.is_mg = mg_ipc.is_mg_config(None, protocol) or isinstance(engine, (mg_ipc.MgEngine, mg_ipc.MockMgEngine))
        self.is_ds41 = False if self.is_mg else ds41.is_deepseek41_model(tok, tmpl, {"protocol": protocol} if protocol else None)
        self.is_m5 = False if self.is_mg else m5.is_m5_model(tok, tmpl, {"protocol": protocol} if protocol else None)
        if self.is_mg:
            # Muse Glimmer 1.5: in-engine ViT-G/14 BF16 Vision & Language Guard OFF
            lang_guard_cfg = lg.LangGuardConfig(enabled=False, mode="off", mode_explicit=True)
        elif self.is_m5:
            # Mistral 5 Nano: text-only & Language Guard unsupported -> force both OFF
            self.is_ds41 = False
            self.vision = None
            lang_guard_cfg = lg.LangGuardConfig(enabled=False, mode="off", mode_explicit=True)
        self.keepwarm_s, self.default_max = float(keepwarm or 0), default_max_tokens
        self.reasoning_budget_tokens = int(reasoning_budget_tokens or 0)
        self.keep_awake = keep_awake
        self.tok = cc.LockedTokenizer(tok) if not isinstance(tok, cc.LockedTokenizer) else tok
        self.ptc = cc.PromptTokenCache(self.tok, maxsize=32)
        self.lang_guard = lg.LangGuardManager(tok, lang_guard_cfg, engine_env=engine_env, cvec_cfg=cvec_cfg)
        if isinstance(cvec_cfg, mg_ipc.MgControlVectorManager):
            self.cvec = cvec_cfg
        else:
            self.cvec = cv.ControlVectorManager(cvec_cfg, engine_env=engine_env)
        if not self.is_m5 and not self.is_mg and self.lang_guard.effective_mode() != "off":
            self.lang_guard.warmup(engine)
        self.fifo, self.engine_failure = FifoLock(), None
        self.history = collections.deque(maxlen=32)
        self.keepwarm_stats = dict(count=0, last_ok_ts=None, last_ms=None, failures=0)
        self.since = time.time()
        self.started_at = time.time()
        self.conversation_save_dir = None if self.ephemeral else conversation_save_dir
        self.api_key = api_key if isinstance(api_key, str) and api_key.strip() else None
        self._stat_lock = threading.Lock()
        self.structured_stats = {"requests": 0, "valid_json": 0, "invalid_json": 0, "retries": 0, "schema_invalid": 0}
        self.totals = dict(requests=0, prompt_tokens=0, reused=0, output_tokens=0, prompt_ms=0.0, decode_ms=0.0,
                           drafts_offered=0, drafts_accepted=0, l1_hits=0, l1_lookups=0)
        self.live = dict(state="idle", prompt_read=0, prompt_total=0, generated=0, tok_s=0.0)
        self.last_request_at = time.time()
        self.stop_ev = threading.Event()
        self.mu = threading.Lock()
        self._lg_reg_lock = threading.Lock()
        self._batch_live = {}                        # per-request live progress in multi-slot mode (guarded by self.mu)
        if self.keepwarm_s > 0:
            threading.Thread(target=self._keepwarm, daemon=True).start()

    def _reasoning_budget(self, req):
        v = None
        if isinstance(req, dict):
            v = req.get("thinking_budget")
            if v is None:
                eb = req.get("extra_body")
                if isinstance(eb, dict):
                    v = eb.get("thinking_budget")
            if v is None:
                v = req.get("reasoning_budget_tokens")
        if v is None:
            v = self.reasoning_budget_tokens
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"reasoning_budget_tokens={v!r}: expected an integer (0: no budget)")
        return v if v > 0 else None

    def _m5_thinking_budget(self, req, max_new, thinking, *, req_behavior_profile=None):
        """Resolve M5 Thinking Budget Cap: explicit thinking_budget / reasoning_budget_tokens (0 disables)
        or per-request m5_behavior_profile or default int(max_new * max_think_frac) when thinking=True."""
        if not thinking:
            return None
        explicit = None
        if isinstance(req, dict):
            for key in ("thinking_budget", "reasoning_budget_tokens"):
                if key in req and req.get(key) is not None:
                    explicit = req.get(key)
                    break
            if explicit is None:
                eb = req.get("extra_body")
                if isinstance(eb, dict) and eb.get("thinking_budget") is not None:
                    explicit = eb.get("thinking_budget")
        if explicit is not None:
            if isinstance(explicit, float) and explicit.is_integer():
                explicit = int(explicit)
            if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 0:
                raise ValueError(f"thinking_budget={explicit!r}: expected an integer >= 0")
            return explicit if explicit > 0 else None
        if req_behavior_profile is not None:
            pspec = m5.get_m5_behavior_profile_spec(req_behavior_profile)
            p_rbt = int(pspec["reasoning_budget_tokens"])
            p_mtf = float(pspec["max_think_frac"])
            if p_rbt > 0:
                if p_mtf > 0.0 and max_new >= 256:
                    return min(p_rbt, max(1, int(max_new * p_mtf)))
                return p_rbt
            if p_mtf > 0.0 and max_new >= 256:
                return max(1, int(max_new * p_mtf))
            return None
        if self.reasoning_budget_tokens > 0:
            if self.m5_behavior_profile is not None and self.max_think_frac > 0.0 and max_new >= 256:
                return min(self.reasoning_budget_tokens, max(1, int(max_new * self.max_think_frac)))
            return self.reasoning_budget_tokens
        if self.max_think_frac > 0.0 and max_new >= 256:
            return max(1, int(max_new * self.max_think_frac))
        return None

    def _ds41_thinking_budget(self, req, max_new, thinking, *, reasoning_effort=None):
        """Phase XT-10E: Resolve ArcHitecture-X (DeepSeek-V4.1) native inline thinking budget.

        Priority:
          1. Per-request explicit `thinking_budget` / `extra_body.thinking_budget` / `reasoning_budget_tokens` (0 disables)
          2. Per-request `max_think_frac` (0.0 disables)
          3. Server-level `reasoning_budget_tokens` (> 0)
          4. Per-request `reasoning_effort` in ("low", "minimal") -> min(384, max(1, int(max_new * 0.5)))
          5. Explicit server-level `max_think_frac` (> 0.0) when `max_new >= 64`
        Returns None when no budget is configured (preserves existing default behavior with zero regressions).
        """
        if not thinking:
            return None
        explicit = None
        req_mtf = None
        if isinstance(req, dict):
            for key in ("thinking_budget", "reasoning_budget_tokens"):
                if key in req and req.get(key) is not None:
                    explicit = req.get(key)
                    break
            if explicit is None:
                eb = req.get("extra_body")
                if isinstance(eb, dict) and eb.get("thinking_budget") is not None:
                    explicit = eb.get("thinking_budget")
            if "max_think_frac" in req and req.get("max_think_frac") is not None:
                req_mtf = req.get("max_think_frac")
            elif isinstance(req.get("extra_body"), dict) and req["extra_body"].get("max_think_frac") is not None:
                req_mtf = req["extra_body"].get("max_think_frac")
        if explicit is not None:
            if isinstance(explicit, float) and explicit.is_integer():
                explicit = int(explicit)
            if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 0:
                raise ValueError(f"thinking_budget={explicit!r}: expected an integer >= 0")
            return explicit if explicit > 0 else None
        if req_mtf is not None:
            if isinstance(req_mtf, bool) or not isinstance(req_mtf, (int, float)) or not (0.0 <= float(req_mtf) <= 1.0):
                raise ValueError(f"max_think_frac={req_mtf!r}: expected a float in [0.0, 1.0]")
            fval = float(req_mtf)
            return max(1, int(max_new * fval)) if (fval > 0.0 and max_new >= 4) else None
        if self.reasoning_budget_tokens > 0:
            return self.reasoning_budget_tokens
        if isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() in ("low", "minimal"):
            return min(384, max(1, int(max_new * 0.5)))
        if getattr(self, "_explicit_max_think_frac", False) and self.max_think_frac > 0.0 and max_new >= 64:
            return max(1, int(max_new * self.max_think_frac))
        return None

    def _lg_register(self):
        """lang_guard.ensure_registered under a lock; lock-free fast path once registered for this engine process."""
        lgm, eng = self.lang_guard, self.engine
        if getattr(lgm, "_registered", False) and getattr(lgm, "_registered_proc_key", None) == (
                id(eng), id(getattr(eng, "proc", None))):
            return True
        with self._lg_reg_lock:
            return lgm.ensure_registered(eng)

    def batch_info(self):
        """Multi-slot dispatcher status (all zero/False for single-slot engines)."""
        try:
            bs = int(getattr(self.engine, "batch_slots", 0) or 0)
        except (TypeError, ValueError):
            bs = 0
        fn = getattr(self.engine, "batch_stats", None)
        st = fn() if (bs >= 2 and callable(fn)) else {}
        return {"batch_slots": bs, "batch_enabled": bs >= 2, "active_slots": int(st.get("active_slots", 0) or 0),
                "waiting_slots": int(st.get("waiting_slots", 0) or 0)}

    def _use_batch(self, req):
        try:
            bs = int(getattr(self.engine, "batch_slots", 0) or 0)
        except (TypeError, ValueError):
            bs = 0
        return bs >= 2 and callable(getattr(self.engine, "generate_batch", None)) and not req.get("logprobs")

    def _batch_live_update(self, rid, generated=None, tg=None):
        """Record per-request progress and refresh the aggregate live view. Caller holds self.mu."""
        if rid is None:
            return
        if generated is None:
            self._batch_live.pop(rid, None)
        else:
            self._batch_live[rid] = (generated, tg)
        if self._batch_live:
            now = time.time()
            self.live.update(state="generating", generated=sum(g for g, _ in self._batch_live.values()),
                             tok_s=sum(g / max(1e-6, now - t) for g, t in self._batch_live.values() if t))
        else:
            self.live.update(state="idle", generated=0)

    # ---- status -------------------------------------------------------
    def loaded(self):
        return bool(self.engine and self.engine.ready.is_set() and self.engine.alive() and self.engine_failure is None)

    def reported_ctx(self):
        return self.engine.max_context or self.engine.known_ctx

    def metrics(self):
        with self.mu:
            bi = self.batch_info()
            live = dict(self.live, queued=self.fifo.waiting, prefill_tok_s_mean=self.engine.prefill_tok_s_mean,
                        batch_slots=bi["batch_slots"], active_slots=bi["active_slots"],
                        waiting_slots=bi["waiting_slots"])
            if live["state"] == "idle" and bi["active_slots"] > 0:
                live["state"] = "busy"
            if not self.loaded() and live["state"] == "idle":
                live["state"] = "unloaded"
            tot_d = dict(self.totals, since=self.since)
            tot_l = int(tot_d.get("l1_lookups") or 0)
            tot_h = int(tot_d.get("l1_hits") or 0)
            l1_hr = round(tot_h / tot_l, 6) if tot_l > 0 else 0.0
            tot_d["l1_hit_rate"] = l1_hr
            return {**bi, "engine": {"model": self.model_name, "max_context": self.reported_ctx(),
                               "images": self.vision is not None, **self.engine.info},
                    "live": live, "requests": list(reversed(self.history)),
                    "totals": tot_d, "l1_hit_rate": l1_hr, "time": time.time(),
                    "engine_failure": self.engine_failure, "latency_summary": self._latency_summary(),
                    "keepwarm": dict(self.keepwarm_stats), "prompt_cache": self.ptc.stats(),
                    "vision": self.vision.stats() if hasattr(self.vision, "stats") else None,
                    "runtime_control": self._runtime_control_metrics(),
                    "uptime_s": round(max(0.0, time.time() - self.started_at), 1),
                    "conversations": conv.summarize_conversations(self.conversation_save_dir),
                    "structured_outputs": self.structured_snapshot(),
                    "auth_enabled": bool(self.api_key)}

    def structured_snapshot(self):
        with self._stat_lock:
            return dict(self.structured_stats)

    def record_structured(self, key):
        with self._stat_lock:
            self.structured_stats[key] += 1

    def _runtime_control_metrics(self):
        info = getattr(self.engine, "info", None)
        rc = self.lang_guard.metrics(info)
        rc["control_vector"] = self.cvec.metrics(info)
        rc["top_nsigma_default"] = self.top_nsigma_default
        rc["default_temperature"] = self.default_temperature
        rc["reasoning_budget_tokens"] = self.reasoning_budget_tokens
        rc["default_enable_thinking"] = self.default_enable_thinking
        rc["default_reasoning_effort"] = self.default_reasoning_effort
        if self.is_m5:
            rc["lang_guard_supported"] = False
            rc["m5_behavior_profile"] = self.m5_behavior_profile or "standard"
            rc["m5_clean_system_prompt"] = bool(self.m5_clean_system_prompt)
            rc["max_think_frac"] = float(self.max_think_frac)
        elif self.is_mg:
            rc["lang_guard_supported"] = False
            rc["mg_profile"] = getattr(self.cvec, "active_profile", "standard")
        return rc

    def reset_conversation(self):
        """Reset conversation KV/checkpoints and trigger Dynamic L1 STRP core restore when supported."""
        if not self.loaded():
            raise EngineStarting("engine is not ready")
        fn = getattr(self.engine, "reset_conv", None)
        self.fifo.acquire()
        try:
            if not callable(fn):
                return {"ok": True, "engine_reset": False, "detail": "reset_conv not supported"}
            try:
                reply = fn()
                return {"ok": True, "engine_reset": True, "detail": str(reply)}
            except ValueError as e:
                if "unknown command" in str(e).lower():
                    return {"ok": True, "engine_reset": False, "detail": str(e)}
                raise
        finally:
            self.fifo.release()

    def _latency_summary(self):
        """Ordinary (non-keepwarm) requests in `history` only. Caller holds self.mu."""
        h = list(self.history)
        ttft = [r["ttft_ms"] for r in h if r.get("ttft_ms") is not None]
        tok_ms = [r["tokenize_ms"] for r in h if r.get("tokenize_ms") is not None]
        vis = [r["vision_ms"] for r in h if r.get("vision_ms")]
        ptoks = sum(r.get("prompt_tokens") or 0 for r in h)
        return {"samples": len(h), "ttft_ms_p50": _pct(ttft, 0.5), "ttft_ms_p95": _pct(ttft, 0.95),
                "tokenize_ms_mean": (sum(tok_ms) / len(tok_ms)) if tok_ms else 0.0,
                "vision_ms_mean": (sum(vis) / len(vis)) if vis else 0.0,
                "prefix_reuse_rate": (sum(r.get("reused_tokens") or 0 for r in h) / ptoks) if ptoks else 0.0}

    def _events_mg(self, req, cancel_ev, internal_keepwarm=False):
        """Dedicated ArcHitecture-MG (Muse Glimmer 1.5) generation path (SSE & non-stream, Tools, Vision, Zero-Regraph CVec)."""
        t0 = time.time()
        ka = self.keep_awake
        if ka is not None:
            ka.acquire()
        held = False
        rec = {"time": t0, "finish": "error", "prompt_tokens": 0, "reused": 0, "output_tokens": 0, "reused_tokens": 0,
               "ttft_ms": None, "tokenize_ms": None, "vision_ms": 0.0, "prompt_cache_hit": False}
        try:
            stops = cc.parse_stop(req.get("stop"))
            rf_spec = so.parse_response_format(req.get("response_format"))
            tools = cc.resolve_tool_choice(req.get("tools") or None, req.get("tool_choice"))
            kw = req.get("chat_template_kwargs") or {}
            eb = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}

            req_prof = req.get("mg_profile", eb.get("mg_profile"))
            if req_prof is not None and isinstance(self.cvec, mg_ipc.MgControlVectorManager):
                self.cvec.update_runtime({"profile": str(req_prof)}, getattr(self.engine, "info", None))

            r_effort = req.get("reasoning_effort", kw.get("reasoning_effort"))
            if r_effort is None:
                r_effort = (
                    getattr(self.cvec, "active_reasoning_effort", None)
                    or self.default_reasoning_effort
                    or DEFAULT_MG_REASONING_EFFORT
                )

            messages = list(req.get("messages") or [])
            if not messages:
                raise ValueError("messages must be a non-empty list")
            tt = time.time()
            rendered = render_mg_chat_prompt(
                messages,
                tools=tools,
                reasoning_effort=str(r_effort),
                add_generation_prompt=True,
                response_format=req.get("response_format"),
            )
            raw_tok = getattr(self.tok, "_tok", self.tok)
            ids = raw_tok.encode(rendered.text, parse_special=True)
            rec["tokenize_ms"] = (time.time() - tt) * 1000.0

            ctx = self.reported_ctx()
            want = req.get("max_completion_tokens") or req.get("max_tokens") or self.default_max
            if ctx and len(ids) >= ctx:
                raise ValueError("prompt (%d tokens) exceeds context %d" % (len(ids), ctx))
            max_new = max(1, min(int(want), ctx - len(ids)) if ctx else int(want))

            temp = req.get("temperature")
            if temp is None:
                temp = self.default_temperature if self.default_temperature is not None else DEFAULT_MG_SAMPLING["temperature"]
            top_p = req.get("top_p")
            if top_p is None:
                top_p = DEFAULT_MG_SAMPLING["top_p"]
            top_k = req.get("top_k")
            if top_k is None:
                top_k = DEFAULT_MG_SAMPLING["top_k"]

            self.fifo.acquire()
            held = True
            with self.mu:
                self.live.update(state="reading", prompt_read=0, prompt_total=len(ids), generated=0, tok_s=0.0)
            yield ("start",)

            dec = raw_tok.stream_decoder(skip_special=False)
            parser = MgStreamParser(tools=tools)
            sf = cc.StopSequenceFilter(stops)
            stopped = False
            gen_cnt = 0
            tg = None
            meta = {}

            for kind, payload in self.engine.generate_stream(
                ids,
                max_tokens=max_new,
                temperature=float(temp),
                top_p=float(top_p),
                top_k=int(top_k),
                image_sources=rendered.image_sources,
                cancel=cancel_ev,
            ):
                if kind == "tok":
                    if tg is None:
                        tg = time.time()
                    gen_cnt += 1
                    piece = dec.push(int(payload))
                    if piece and not stopped:
                        for ev in parser.feed(piece):
                            if ev.kind == "reasoning" and ev.text:
                                yield ("reasoning", ev.text)
                            elif ev.kind in ("content", "commentary") and ev.text:
                                if stops:
                                    t = sf.feed(ev.text)
                                    if t:
                                        yield ("content", t)
                                    if sf.hit:
                                        stopped = True
                                        cancel_ev.set()
                                        break
                                else:
                                    yield ("content", ev.text)
                            elif ev.kind == "tool_call" and ev.tool_call is not None:
                                yield ("tool_call", {"id": ev.tool_call.id, "name": ev.tool_call.name,
                                                     "arguments": ev.tool_call.arguments_dict})
                    with self.mu:
                        self.live.update(state="generating", generated=gen_cnt,
                                         tok_s=gen_cnt / max(1e-6, time.time() - tg))
                elif kind == "done":
                    meta = dict(payload or {})

            tail = dec.flush()
            if tail and not stopped:
                for ev in parser.feed(tail):
                    if ev.kind == "reasoning" and ev.text:
                        yield ("reasoning", ev.text)
                    elif ev.kind in ("content", "commentary") and ev.text:
                        yield ("content", ev.text)
                    elif ev.kind == "tool_call" and ev.tool_call is not None:
                        yield ("tool_call", {"id": ev.tool_call.id, "name": ev.tool_call.name,
                                             "arguments": ev.tool_call.arguments_dict})
            if stops and sf.buf and not stopped:
                yield ("content", sf.flush())

            end_evs, turn = parser.finish(hit_length_limit=(gen_cnt >= max_new))
            for ev in end_evs:
                if ev.kind == "tool_call" and ev.tool_call is not None:
                    yield ("tool_call", {"id": ev.tool_call.id, "name": ev.tool_call.name,
                                         "arguments": ev.tool_call.arguments_dict})

            dur = time.time() - t0
            p_toks = int(meta.get("prompt_tokens") or len(ids))
            dms = float(meta.get("decode_ms") or 0.0)
            pms = float(meta.get("prefill_ms") or 0.0)
            vms = float(meta.get("vision_ms") or 0.0)
            tps = (gen_cnt / (dms / 1000.0)) if dms > 0.0 else (gen_cnt / max(1e-6, time.time() - (tg or t0)))
            rec = {"time": time.time(), "duration_s": dur, "finish": turn.finish_reason, "prompt_tokens": p_toks,
                   "reused": 0, "reused_tokens": 0, "output_tokens": gen_cnt,
                   "ttft_ms": ((tg - t0) * 1000.0) if tg else None, "tokenize_ms": rec["tokenize_ms"],
                   "vision_ms": vms, "prompt_cache_hit": False, "prompt_total": p_toks, "prompt_read": p_toks,
                   "engine_generated": gen_cnt, "prompt_ms": pms, "decode_ms": dms, "decode_tok_s": tps,
                   "l1_hits": 0, "l1_lookups": 0, "hit_rate": 0.0, "drafts_offered": 0, "drafts_accepted": 0,
                   "wallclock_s": dur}
            yield ("done", {"finish": turn.finish_reason,
                            "usage": {"prompt_tokens": p_toks, "completion_tokens": gen_cnt,
                                      "total_tokens": p_toks + gen_cnt},
                            "tok_s": tps, "response_format": rf_spec})
        except Exception as e:
            if isinstance(e, ValueError):
                raise
            self.engine_failure = str(e)
            raise EngineDied(str(e))
        finally:
            with self.mu:
                if not internal_keepwarm:
                    self.history.append(rec)
                    t = self.totals
                    t["requests"] += 1
                    for k in ("prompt_tokens", "reused", "output_tokens", "prompt_ms", "decode_ms"):
                        t[k] += rec.get(k, 0)
                self.live.update(state="idle", generated=0)
                self.last_request_at = time.time()
            if held:
                self.fifo.release()
            if ka is not None:
                ka.release()

    # ---- generation ---------------------------------------------------
    def events(self, req, cancel_ev, internal_keepwarm=False, _is_structured_retry=False):
        """Generator: ('start',) then ('reasoning'|'content', str) / ('tool_call', dict) / ('tick',), then ('done', info).
        internal_keepwarm requests are accounted in the `keepwarm` section only (never in history/totals)."""
        if self.is_mg:
            yield from self._events_mg(req, cancel_ev, internal_keepwarm=internal_keepwarm)
            return
        t0 = time.time()
        ka = self.keep_awake
        if ka is not None:
            ka.acquire()
        held, emb_file, encoded = False, None, []
        use_batch, brid, seg_it = False, None, None
        rec = {"time": t0, "finish": "error", "prompt_tokens": 0, "reused": 0, "output_tokens": 0, "reused_tokens": 0,
               "ttft_ms": None, "tokenize_ms": None, "vision_ms": 0.0, "prompt_cache_hit": False}
        try:
            # ---- preparation: runs outside the FifoLock so it never blocks another request's GPU work ----
            budget = self._reasoning_budget(req)
            stops = cc.parse_stop(req.get("stop"))
            rf_spec = so.parse_response_format(req.get("response_format"))
            tools = cc.resolve_tool_choice(req.get("tools") or None, req.get("tool_choice"))
            kw = req.get("chat_template_kwargs") or {}
            r_effort = req.get("reasoning_effort")
            if r_effort is None:
                r_effort = kw.get("reasoning_effort")
            if r_effort is None and self.default_reasoning_effort is not None:
                r_effort = self.default_reasoning_effort
            r_preserve = kw.get("preserve_thinking")
            if r_preserve is None:
                r_preserve = req.get("preserve_thinking")
            raw_prefix = req.get("architec_prefix")
            if raw_prefix is None:
                raw_prefix = req.get("strata_prefix")  # hidden legacy field
            if raw_prefix is not None:
                cc.validate_architec_prefix(raw_prefix)
            tt = time.time()
            req_m5_prof = None
            if self.is_m5:
                eb = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}
                raw_m5p = req.get("m5_behavior_profile", eb.get("m5_behavior_profile"))
                req_m5_prof = m5.resolve_m5_behavior_profile(raw_m5p) if raw_m5p is not None else None
                raw_clean_sys = req.get("m5_clean_system_prompt", eb.get("m5_clean_system_prompt"))
                if raw_clean_sys is not None:
                    eff_clean_sys = bool(raw_clean_sys)
                elif req_m5_prof is not None:
                    eff_clean_sys = bool(m5.get_m5_behavior_profile_spec(req_m5_prof)["m5_clean_system_prompt"])
                else:
                    eff_clean_sys = self.m5_clean_system_prompt
                # Tekken v15: no radical fold / Language Guard on this path
                messages = list(req.get("messages") or [])
                if rf_spec is not None:
                    messages = so.apply_response_format_messages(messages, rf_spec)
                    if not _is_structured_retry:
                        self.record_structured("requests")
                req_en_th = kw.get("enable_thinking", req.get("enable_thinking"))
                if req_en_th is None:
                    req_en_th = self.default_enable_thinking
                prompt, special_spans, images, thinking = m5.render_m5_messages(
                    messages,
                    tools=tools,
                    enable_thinking=True if req_en_th is None else bool(req_en_th),
                    reasoning_effort=r_effort,
                    response_format=rf_spec,
                    add_generation_prompt=True,
                    clean_system_prompt=eff_clean_sys,
                )
                ids = m5.encode_m5_prompt(self.tok, prompt, special_spans)
                rec["prompt_cache_hit"] = False
                rec["tokenize_ms"] = (time.time() - tt) * 1000.0
                resolved_prefix = None
            elif self.is_ds41:
                messages = list(req.get("messages") or [])
                messages, _folded = rf.fold_messages_radicals(messages, env=self.lang_guard._merged_env())
                if _folded:
                    self.lang_guard.note_radicals_folded(_folded)
                if rf_spec is not None:
                    messages = so.apply_response_format_messages(messages, rf_spec)
                    if not _is_structured_retry:
                        self.record_structured("requests")
                t_mode_req = req.get("thinking_mode", kw.get("thinking_mode"))
                drop_th = kw.get("drop_thinking", req.get("drop_thinking", True))
                req_en_th = kw.get("enable_thinking", req.get("enable_thinking"))
                if req_en_th is None and t_mode_req is None and req.get("thinking") is None and kw.get("thinking") is None:
                    req_en_th = self.default_enable_thinking
                prompt, special_spans, images, thinking = ds41.render_ds41_messages(
                    messages,
                    tools=tools,
                    response_format=rf_spec,
                    thinking_mode=t_mode_req,
                    enable_thinking=req_en_th,
                    reasoning_effort=r_effort,
                    drop_thinking=drop_th,
                    add_generation_prompt=True,
                )
                ids = ds41.encode_ds41_prompt(self.tok, prompt, special_spans)
                rec["prompt_cache_hit"] = False
                rec["tokenize_ms"] = (time.time() - tt) * 1000.0
                if images:
                    if self.vision is None:
                        raise ValueError("this server has no vision encoder")
                    tv = time.time()
                    encoded = self.vision.encode_all(images)
                    ids = ds41.expand_ds41_image_tokens(ids, self.tok, encoded)
                    emb_file = self.vision.combine_embeddings(encoded)
                    rec["vision_ms"] = (time.time() - tv) * 1000.0
                resolved_prefix = None
            else:
                messages, images = cc.extract_messages_and_images(req)
                messages, _folded = rf.fold_messages_radicals(messages, env=self.lang_guard._merged_env())
                if _folded:
                    self.lang_guard.note_radicals_folded(_folded)
                if rf_spec is not None:
                    messages = so.apply_response_format_messages(messages, rf_spec)
                    if not _is_structured_retry:
                        self.record_structured("requests")
                eff_en_th = kw.get("enable_thinking", req.get("enable_thinking"))
                if eff_en_th is None:
                    eff_en_th = self.default_enable_thinking
                if raw_prefix is None:
                    prompt = self.tmpl.render(messages, tools, True, eff_en_th,
                                               reasoning_effort=r_effort, preserve_thinking=r_preserve)
                    thinking = prompt.rstrip().endswith("<think>")
                    ids, rec["prompt_cache_hit"] = self.ptc.encode(prompt)
                else:
                    prompt, ids = cc.render_and_encode_with_literal_protection(
                        self.tmpl, self.tok, messages, tools, True, eff_en_th,
                        reasoning_effort=r_effort, preserve_thinking=r_preserve,
                    )
                    thinking = prompt.rstrip().endswith("<think>")
                    rec["prompt_cache_hit"] = False
                rec["tokenize_ms"] = (time.time() - tt) * 1000.0
                if images:
                    if self.vision is None:
                        raise ValueError("this server has no vision encoder")
                    tv = time.time()
                    encoded = self.vision.encode_all(images)
                    ids = cc.expand_image_tokens(ids, self.tok, encoded)
                    emb_file = self.vision.combine_embeddings(encoded)
                    rec["vision_ms"] = (time.time() - tv) * 1000.0
                elif cc.IMAGE_PLACEHOLDER in prompt:
                    ids = cc.expand_image_tokens(ids, self.tok, [])
                resolved_prefix = None
                if raw_prefix is not None:
                    resolved_prefix = cc.resolve_architec_prefix(
                        raw_prefix, messages, tools, eff_en_th, ids, self.tmpl, self.tok,
                        has_images=bool(images), reasoning_effort=r_effort, preserve_thinking=r_preserve,
                    )
            ctx = self.reported_ctx()
            want = req.get("max_completion_tokens") or req.get("max_tokens") or self.default_max
            if ctx and len(ids) >= ctx:
                raise ValueError("prompt (%d tokens) exceeds context %d" % (len(ids), ctx))
            max_new = max(1, min(int(want), ctx - len(ids)) if ctx else int(want))
            sampling = {k: req.get(k) for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                                                "frequency_penalty", "presence_penalty", "seed", "logit_bias")}
            if sampling.get("temperature") is None and not internal_keepwarm:
                if self.is_m5 and req_m5_prof is not None:
                    sampling["temperature"] = float(m5.get_m5_behavior_profile_spec(req_m5_prof)["default_temperature"])
                elif self.default_temperature is not None:
                    sampling["temperature"] = self.default_temperature
            if self.is_m5 and not internal_keepwarm:
                eff_m5_samp_prof = req_m5_prof if req_m5_prof is not None else self.m5_behavior_profile
                m5.apply_m5_sampling_defaults(sampling, behavior_profile=eff_m5_samp_prof)
                m5_tb = self._m5_thinking_budget(req, max_new, thinking, req_behavior_profile=req_m5_prof)
                if m5_tb is not None and m5_tb > 0:
                    if isinstance(self.engine, ArchitecEngine):
                        sampling["max_think_tokens"] = m5_tb
                        ts_id = m5._special_id(m5._unwrap_tok(self.tok), m5.THINK_START)
                        te_id = m5._special_id(m5._unwrap_tok(self.tok), m5.THINK_END)
                        if ts_id is not None:
                            sampling["think_start_id"] = int(ts_id)
                        if te_id is not None:
                            sampling["think_end_id"] = int(te_id)
                        budget = None  # Handled in-engine with 0-overhead [/THINK] transition
                    else:
                        budget = m5_tb
                else:
                    budget = None
            elif self.is_ds41 and not internal_keepwarm:
                ds4_tb = self._ds41_thinking_budget(req, max_new, thinking, reasoning_effort=r_effort)
                if ds4_tb is not None and ds4_tb > 0:
                    if isinstance(self.engine, ArchitecEngine):
                        sampling["max_think_tokens"] = int(ds4_tb)
                        raw_tok = ds41._unwrap_tok(self.tok)
                        ts_ids = self.tok.encode(ds41.THINK_START, parse_special=True) if hasattr(self.tok, "encode") else []
                        te_ids = self.tok.encode(ds41.THINK_END, parse_special=True) if hasattr(self.tok, "encode") else []
                        if len(ts_ids) == 1:
                            sampling["think_start_id"] = int(ts_ids[0])
                        if len(te_ids) == 1:
                            sampling["think_end_id"] = int(te_ids[0])
                        if hasattr(self.tok, "encode"):
                            c_ids = self.tok.encode("\n" + ds41.THINK_END + "\n\n", parse_special=True)
                            if c_ids:
                                sampling["think_close_ids"] = [int(x) for x in c_ids]
                        elif hasattr(raw_tok, "encode"):
                            c_ids = raw_tok.encode("\n" + ds41.THINK_END + "\n\n", parse_special=True)
                            if c_ids:
                                sampling["think_close_ids"] = [int(x) for x in c_ids]
                        budget = None  # Handled natively inside architec-ds4 with zero re-prefill
                    else:
                        budget = int(ds4_tb)
            tns = resolve_request_top_nsigma(req, self.top_nsigma_default)   # ValueError -> HTTP 400
            if tns > 0.0:
                sampling["top_nsigma"] = tns    # absent when off: the GEN / BGEN line stays byte-identical
            ckpt = req.get("architec_checkpoint")
            if ckpt is None:
                ckpt = req.get("strata_checkpoint")  # hidden legacy field
            sampling["architec_checkpoint"] = ckpt
            if resolved_prefix:
                sampling["architec_prefix"] = resolved_prefix
            lg_plan = None if self.is_m5 else self.lang_guard.resolve_request(
                req, messages, thinking, internal_keepwarm=internal_keepwarm, prompt_ids=ids,
                structured_json=bool(rf_spec),
                engine_supports_ctx=bool((getattr(self.engine, "info", None) or {}).get("bias_ctx")),
                engine_supports_think_lite=bool((getattr(self.engine, "info", None) or {}).get("bias_think_lite")),
            )
            cvec_plan = self.cvec.resolve_request(
                req, getattr(self.engine, "info", None), internal_keepwarm=internal_keepwarm
            )
            if self.is_m5:
                parser = m5.M5IncrementalOutputParser(thinking, tools)
            else:
                parser = ds41.Ds41IncrementalOutputParser(thinking, tools) if self.is_ds41 else cc.IncrementalOutputParser(thinking, tools)
            use_batch = self._use_batch(req)
            if use_batch:
                brid = object()                       # no FifoLock: slots run in parallel inside the engine
            else:
                self.fifo.acquire()
                held = True
            if lg_plan is not None and self._lg_register():
                sampling.update(lg_plan)
            if cvec_plan is not None:
                sampling.update(cvec_plan)
            with self.mu:
                if use_batch:
                    if not self._batch_live:
                        self.live.update(state="reading", prompt_read=0, prompt_total=len(ids), generated=0, tok_s=0.0)
                    self._batch_live[brid] = (0, None)
                else:
                    self.live.update(state="reading", prompt_read=0, prompt_total=len(ids), generated=0, tok_s=0.0)
            yield ("start",)
            out, n_calls, tg = [], 0, None
            dec, sf, stopped = cc.IncrementalTokenDecoder(self.tok), cc.StopSequenceFilter(stops), False

            def route(evs):
                """parser events -> events to emit, applying `stop` to content (held-back text keeps event order)."""
                nonlocal stopped
                res = []
                for ev in evs:
                    if stopped:
                        break
                    if ev[0] == "content" and stops:
                        t = sf.feed(ev[1])
                        if t:
                            res.append(("content", t))
                        stopped = sf.hit
                        continue
                    if stops and sf.buf:
                        res.append(("content", sf.flush()))
                    res.append(ev)
                return res
            eos = set(getattr(self.tok, "eos_ids", None) or [])
            prompt_cur = list(ids)
            cur_emb = str(emb_file) if emb_file else None
            segments = []
            thought, wrapped, eng_fin = 0, False, "stop"
            while len(out) < max_new and not cancel_ev.is_set():
                seg_cancel = threading.Event()
                seg_out, seg_wrap = [], False
                rem_new = max_new - len(out)
                seg_stats = {}
                if use_batch:
                    seg_it = self.engine.generate_batch(prompt_cur, rem_new, sampling, seg_cancel, embeddings=cur_emb,
                                                        stats_out=seg_stats)
                else:
                    seg_it = self.engine.generate(prompt_cur, rem_new, sampling, seg_cancel, embeddings=cur_emb)
                for item in seg_it:
                    if cancel_ev.is_set():
                        seg_cancel.set()
                    if item is None:
                        if not use_batch:
                            with self.mu:
                                self.live.update(prompt_read=self.engine.progress,
                                                 prompt_total=self.engine.progress_total or len(prompt_cur))
                        yield ("tick",)
                        continue
                    if seg_wrap or stopped or cancel_ev.is_set():
                        continue
                    if item in eos:
                        seg_cancel.set()
                        continue
                    if tg is None:
                        tg = time.time()
                    seg_out.append(item)
                    out.append(item)
                    delta = dec.push(item)
                    with self.mu:
                        if use_batch:
                            self._batch_live_update(brid, len(out), tg)
                        else:
                            self.live.update(state="generating", generated=len(out),
                                             tok_s=len(out) / max(1e-6, time.time() - tg))
                    if delta:
                        for ev in route(parser.feed(delta)):
                            n_calls += ev[0] == "tool_call"
                            yield ev
                        if stopped:
                            seg_cancel.set()
                            continue
                    if thinking and parser.state == "reasoning":
                        thought += 1
                        if budget is not None and not wrapped and thought >= budget:
                            seg_wrap = True
                            seg_cancel.set()
                tail = dec.flush()
                if tail and not stopped:
                    for ev in route(parser.feed(tail)):
                        n_calls += ev[0] == "tool_call"
                        yield ev
                segments.append(dict(seg_stats) if use_batch else dict(self.engine.last or {}))
                eng_fin = str(segments[-1].get("finish", "stop"))
                if stopped or not seg_wrap or cancel_ev.is_set() or parser.state != "reasoning":
                    break
                wrapped = True
                extra = (m5.encode_m5_wrap_up(self.tok) if self.is_m5
                         else self.tok.encode(REASONING_WRAP_UP, parse_special=True))
                if max_new - len(out) - len(extra) < 1:
                    break
                out.extend(extra)
                delta = "".join(dec.push(t) for t in extra) + dec.flush()
                for ev in route(parser.feed(delta)):
                    n_calls += ev[0] == "tool_call"
                    yield ev
                prompt_cur = prompt_cur + seg_out + extra
                cur_emb = None
                if "bias_phase" in sampling:
                    sampling = dict(sampling, bias_phase="always")
            for ev in route(parser.finish() if not stopped else []):
                n_calls += ev[0] == "tool_call"
                yield ev
            if stops and not stopped and sf.buf:
                yield ("content", sf.flush())
            gen = len(out)
            finish = ("tool_calls" if n_calls else "stop" if stopped
                      else ("length" if (eng_fin == "length" or gen >= max_new) else "stop"))
            dur = time.time() - t0
            dms = sum(float(s.get("decode_ms") or 0) for s in segments)
            pms = sum(float(s.get("prompt_ms") or 0) for s in segments)
            hits = sum(int(s.get("hits") or 0) for s in segments)
            lookups = sum(int(s.get("lookups") or 0) for s in segments)
            reused = int(segments[0].get("reused") or 0) if segments else 0
            rec = {"time": time.time(), "duration_s": dur, "finish": finish, "prompt_tokens": len(ids),
                   "reused": reused, "reused_tokens": reused, "output_tokens": gen,
                   "ttft_ms": ((tg - t0) * 1000.0) if tg else None, "tokenize_ms": rec["tokenize_ms"],
                   "vision_ms": rec["vision_ms"], "prompt_cache_hit": rec["prompt_cache_hit"],
                   "prompt_total": len(ids) if use_batch else (self.engine.progress_total or len(ids)),
                   "prompt_read": len(ids) if use_batch else self.engine.progress,
                   "engine_generated": sum(int(s.get("generated") or 0) for s in segments),
                   "prompt_ms": pms, "decode_ms": dms, "decode_tok_s": (gen / (dms / 1000.0)) if dms > 0 else 0.0,
                   "l1_hits": hits, "l1_lookups": lookups,
                   "hit_rate": (hits / lookups) if lookups else 0.0,
                   "drafts_offered": sum(int(s.get("drafts_offered") or 0) for s in segments),
                   "drafts_accepted": sum(int(s.get("drafts_accepted") or 0) for s in segments), "wallclock_s": dur}
            tps = rec["decode_tok_s"] or (gen / max(1e-6, time.time() - (tg or t0)))
            yield ("done", {"finish": finish, "usage": {"prompt_tokens": len(ids), "completion_tokens": gen,
                                                        "total_tokens": len(ids) + gen}, "tok_s": tps,
                                "response_format": rf_spec})
        except EngineDied as e:
            self.engine_failure = str(e)
            raise
        finally:
            if use_batch and seg_it is not None:
                seg_it.close()                        # consumer abort: BSTOP + drain BDONE before the slot is reused
            if emb_file and Path(str(emb_file)).name.startswith("comb-"):
                if self.ephemeral:
                    _scrub_unlink(emb_file)
                else:
                    try:
                        os.unlink(str(emb_file))
                    except OSError:
                        pass
            if encoded and hasattr(self.vision, "release"):
                self.vision.release(encoded)
            with self.mu:
                if not internal_keepwarm:
                    self.history.append(rec)
                    t = self.totals
                    t["requests"] += 1
                    for k in ("prompt_tokens", "reused", "output_tokens", "prompt_ms", "decode_ms", "drafts_offered",
                              "drafts_accepted", "l1_hits", "l1_lookups"):
                        t[k] += rec.get(k, 0)
                if use_batch:
                    self._batch_live_update(brid)
                else:
                    self.live.update(state="idle", generated=0)
                self.last_request_at = time.time()
            if held:
                self.fifo.release()
            if ka is not None:
                ka.release()

    # ---- keepwarm -----------------------------------------------------
    def _keepwarm(self):
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0,
               "architec_checkpoint": False}
        while not self.stop_ev.wait(min(1.0, max(0.05, self.keepwarm_s / 4))):
            if not self.loaded() or self.fifo.busy() or time.time() - self.last_request_at < self.keepwarm_s:
                continue
            bi = self.batch_info()
            if bi["active_slots"] > 0 or bi["waiting_slots"] > 0:
                continue
            t1 = time.time()
            try:
                for _ in self.events(req, threading.Event(), internal_keepwarm=True):
                    pass
                with self.mu:
                    self.keepwarm_stats.update(count=self.keepwarm_stats["count"] + 1, last_ok_ts=time.time(),
                                               last_ms=(time.time() - t1) * 1000.0)
            except Exception:
                with self.mu:
                    self.keepwarm_stats["failures"] += 1

    def close(self):
        self.stop_ev.set()
        if self.keep_awake is not None:
            try:
                self.keep_awake.close()
            except Exception:
                pass
        for c in (self.engine, self.vision):
            if c is None:
                continue
            try:
                c.close() if hasattr(c, "close") else c.shutdown()
            except Exception:
                pass
        if self.ephemeral:
            with self.ptc.mu:
                self.ptc.entries.clear()
            with self.mu:
                self.history.clear()
                self._batch_live.clear()
                self.live.update(state="idle", prompt_read=0, prompt_total=0, generated=0, tok_s=0.0)
                for k in list(self.totals):
                    self.totals[k] = 0.0 if isinstance(self.totals[k], float) else 0


def _tool_json(i, c):
    return {"index": i, "id": c["id"], "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}


class Handler(BaseHTTPRequestHandler):
    server_version = "own-serve/1"

    def log_message(self, *a):
        pass

    @property
    def svc(self):
        return self.server.svc

    def _json(self, code, obj, headers=None):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self, path):
        """True if allowed. Otherwise sends 401 (OpenAI-style) and returns False. Auth is OFF unless an api_key is set."""
        key = self.svc.api_key
        if not key:
            return True
        if self.command == "OPTIONS" or (self.command == "GET" and path in ("/health", "/api/health")):
            return True
        want = key.encode("utf-8")
        cands = []
        parts = (self.headers.get("Authorization") or "").strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            cands.append(parts[1].strip())
        xk = self.headers.get("X-API-Key")
        if xk is not None:
            cands.append(xk.strip())
        ok = False
        for c in cands:
            ok = hmac.compare_digest(c.encode("utf-8"), want) or ok
        if ok:
            return True
        try:
            cl = int(self.headers.get("Content-Length") or 0)
            if 0 < cl <= 65536:
                self.rfile.read(cl)
        except Exception:
            pass
        self._json(401, {"error": {"message": "Invalid or missing API key", "type": "authentication_error",
                                   "code": "invalid_api_key"}}, {"WWW-Authenticate": "Bearer"})
        return False

    def do_GET(self):
        p, s = self.path.split("?")[0], self.svc
        if not self._check_auth(p):
            return
        if p in ("/health", "/api/health"):
            ok = s.loaded()
            h = {"loaded": ok, "status": "ok" if ok else "loading"}
            bi = s.batch_info()
            if bi["batch_enabled"]:                   # legacy single-slot /health stays byte-identical
                h.update(batch_slots=bi["batch_slots"], active_slots=bi["active_slots"])
            if s.ephemeral:
                h["ephemeral"] = True
            self._json(200, h)
        elif p in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [s.model_card()]})
        elif p.startswith(("/v1/models/", "/models/")):
            mid = urllib.parse.unquote(p.split("/models/", 1)[1])
            if s.matches_model_id(mid):
                self._json(200, s.model_card())
            else:
                self._json(404, {"error": {"message": "model not found: %s" % mid}})
        elif p == "/metrics":
            self._json(200, s.metrics())
        elif p == "/v1/internal/cvec":
            self._json(200, s.cvec.status(getattr(s.engine, "info", None)))
        elif p in ("/v1/conversations", "/conversations"):
            self._json(200, conv.list_conversations(s.conversation_save_dir))
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_DELETE(self):
        p, s = self.path.split("?")[0], self.svc
        if not self._check_auth(p):
            return
        pre = next((x for x in ("/v1/conversations/", "/conversations/") if p.startswith(x)), None)
        if pre is None:
            return self._json(404, {"error": {"message": "not found"}})
        sid = urllib.parse.unquote(p[len(pre):])
        if not sid or not conv.is_valid_session_id(sid):
            return self._json(400, {"error": {"message": "invalid conversation id"}})
        if not s.conversation_save_dir:
            return self._json(400, {"error": {"message": "conversation_save is disabled"}})
        try:
            r = conv.delete_conversation(s.conversation_save_dir, sid)
        except ValueError as e:
            return self._json(400, {"error": {"message": str(e)}})
        except OSError as e:
            return self._json(500, {"error": {"message": "delete failed: %s" % e}})
        self._json(404 if r.get("not_found") else 200, r)

    def _tokenize(self, req):
        s = self.svc
        given = [k for k in ("text", "prompt", "messages") if req.get(k) is not None]
        if len(given) != 1:
            return self._json(400, {"error": {"message": 'exactly one of "text", "prompt", "messages" is required'}})
        flags = {}
        for k, d in (("add_special_tokens", None), ("parse_special", None), ("return_tokens", False),
                     ("add_generation_prompt", True), ("enable_thinking", False)):
            v = req.get(k, d)
            if v is not None and not isinstance(v, bool):
                return self._json(400, {"error": {"message": "%s must be a boolean" % k}})
            flags[k] = v
        special = next((flags[k] for k in ("add_special_tokens", "parse_special") if flags[k] is not None), True)
        k = given[0]
        if k == "messages":
            msgs = req["messages"]
            if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
                return self._json(400, {"error": {"message": "messages must be a non-empty list of objects"}})
            try:
                text = s.tmpl.render(msgs, req.get("tools") or None, flags["add_generation_prompt"],
                                     flags["enable_thinking"], reasoning_effort=req.get("reasoning_effort"))
            except Exception as e:
                return self._json(400, {"error": {"message": "cannot render messages: %s" % e}})
        else:
            text = req[k]
            if not isinstance(text, str):
                return self._json(400, {"error": {"message": "%s must be a string" % k}})
        ids = [int(t) for t in s.tok.encode(text, parse_special=special)]
        out = {"model": s.model_name, "count": len(ids), "tokens": ids, "max_context": s.reported_ctx()}
        if flags["return_tokens"]:
            out["token_strings"] = [s.tok.decode([t]) for t in ids]
        self._json(200, out)

    def do_POST(self):
        path = self.path.split("?")[0]
        if not self._check_auth(path):
            return
        is_tok = path in ("/v1/tokenize", "/tokenize")
        if path == "/v1/internal/cvec":
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8"))
                return self._json(200, self.svc.cvec.update_runtime(body, getattr(self.svc.engine, "info", None)))
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})
        if path in ("/v1/conv/reset", "/conv/reset"):
            try:
                cl = int(self.headers.get("Content-Length") or 0)
                if 0 < cl <= 65536:
                    self.rfile.read(cl)
                return self._json(200, self.svc.reset_conversation())
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})
            except (EngineDied, EngineStarting) as e:
                return self._json(503, {"error": {"message": str(e)}})
        if not is_tok and path not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("body must be a JSON object")
        except ValueError as e:
            return self._json(400, {"error": {"message": "bad JSON: %s" % e}})
        if is_tok:
            return self._tokenize(req)
        if not self.svc.loaded():
            return self._json(503, {"error": {"message": "engine is not ready"}})
        cancel = threading.Event()
        gen = self.svc.events(req, cancel)
        try:
            first = next(gen)
        except ValueError as e:
            return self._json(400, {"error": {"message": str(e)}})
        except (EngineDied, EngineStarting, VisionUnavailableError) as e:
            return self._json(503, {"error": {"message": str(e)}})
        except StopIteration:
            return self._json(500, {"error": {"message": "no output"}})
        try:
            if req.get("stream"):
                self._stream(req, gen, cancel)
            else:
                self._full(gen, req)
        finally:
            cancel.set()
            try:
                for _ in gen:                         # drain so the engine reaches DONE and the FIFO lock is released
                    pass
            except Exception:
                pass

    def _head(self, rid):
        return {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": self.svc.model_name}

    def _stream(self, req, gen, cancel):
        rid, w = "chatcmpl-" + uuid.uuid4().hex[:24], self.wfile
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(delta=None, finish=None, **extra):
            c = self._head(rid)
            c["choices"] = [] if delta is None and finish is None else [
                {"index": 0, "delta": delta or {}, "finish_reason": finish}]
            c.update(extra)
            w.write(b"data: " + json.dumps(c, ensure_ascii=False).encode("utf-8") + b"\n\n")
            w.flush()
        try:
            send({"role": "assistant"})
            n, info = 0, {}
            for ev in gen:
                k = ev[0]
                if k == "tick":
                    w.write(b": keep-alive\n\n")
                    w.flush()
                elif k == "reasoning":
                    send({"reasoning_content": ev[1]})
                elif k == "content":
                    send({"content": ev[1]})
                elif k == "tool_call":
                    send({"tool_calls": [_tool_json(n, ev[1])]})
                    n += 1
                elif k == "done":
                    info = ev[1]
            send({}, info.get("finish", "stop"))
            so = req.get("stream_options")
            if not (isinstance(so, dict) and so.get("include_usage") is False):
                send(usage=info.get("usage", {}), timings={"predicted_per_second": info.get("tok_s", 0.0)})
            w.write(b"data: [DONE]\n\n")
            w.flush()
        except (EngineDied, VisionUnavailableError, ValueError) as e:
            try:
                w.write(b"data: " + json.dumps({"error": {"message": str(e)}}).encode("utf-8") + b"\n\ndata: [DONE]\n\n")
            except OSError:
                pass
        except OSError:
            cancel.set()                              # client went away

    @staticmethod
    def _collect(gen):
        text, reasoning, calls, info = [], [], [], {}
        for ev in gen:
            if ev[0] == "content":
                text.append(ev[1])
            elif ev[0] == "reasoning":
                reasoning.append(ev[1])
            elif ev[0] == "tool_call":
                calls.append(_tool_json(len(calls), ev[1]))
            elif ev[0] == "done":
                info = ev[1]
        return text, reasoning, calls, info

    def _full(self, gen, req=None):
        try:
            text, reasoning, calls, info = self._collect(gen)
        except ValueError as e:
            return self._json(400, {"error": {"message": str(e)}})
        except (EngineDied, EngineStarting, VisionUnavailableError) as e:
            return self._json(503, {"error": {"message": str(e)}})
        content = "".join(text)
        rf = info.get("response_format")
        if rf is not None and content and not calls:
            s = self.svc
            new, ok, errs = so.validate_structured_content(content, rf)
            if not ok and req is not None and so.should_retry_structured(rf):
                s.record_structured("retries")
                try:
                    rreq = dict(req, messages=so.build_retry_messages(req.get("messages") or [], content, errs, rf),
                                stream=False)
                    rt, rr, rc, ri = self._collect(s.events(rreq, threading.Event(), _is_structured_retry=True))
                except ValueError as e:
                    return self._json(400, {"error": {"message": str(e)}})
                except (EngineDied, EngineStarting, VisionUnavailableError) as e:
                    return self._json(503, {"error": {"message": str(e)}})
                reasoning, calls, info = rr, rc, ri
                content = "".join(rt)
                if content and not calls:
                    new, ok, errs = so.validate_structured_content(content, rf)
                else:
                    new, ok, errs = content, True, []        # tool calls / empty: nothing to validate
                    rf = None
            if rf is not None:
                content = new
                if ok:
                    s.record_structured("valid_json")
                else:
                    s.record_structured("invalid_json")
                    if errs != [so.SYNTAX_ERROR]:
                        s.record_structured("schema_invalid")
        msg = {"role": "assistant", "content": content or (None if calls else "")}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if calls:
            msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
        self._json(200, {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion",
                         "created": int(time.time()), "model": self.svc.model_name,
                         "choices": [{"index": 0, "message": msg, "finish_reason": info.get("finish", "stop")}],
                         "usage": info.get("usage", {}), "timings": {"predicted_per_second": info.get("tok_s", 0.0)}})


class OwnServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, svc):
        super().__init__(addr, Handler)
        self.svc = svc


def _parse_mg_cvec_layers(raw):
    """Parse `--cvec-layers` / `control_vector.layers` (`"8,46"`, `"8-46"`, `[8, 46]`) into clamped (lo, hi) in [0, 51]."""
    if raw is None:
        return None
    parts = None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        parts = (raw[0], raw[1])
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        for sep in (",", "-", ":", ".."):
            if sep in s:
                toks = [t.strip() for t in s.split(sep, 1)]
                if len(toks) == 2 and toks[0] and toks[1]:
                    parts = (toks[0], toks[1])
                    break
    if parts is None:
        return None
    try:
        lo, hi = int(parts[0]), int(parts[1])
    except (TypeError, ValueError):
        return None
    lo = max(0, min(51, lo))
    hi = max(lo, min(51, hi))
    return lo, hi


def _parse_optional_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("on", "true", "1", "yes"):
            return True
        if low in ("off", "false", "0", "no"):
            return False
    return None


def _resolve_mg_startup_cvec(cfg, cvec_cli, init_prof, cvec_dir, cvec_files, cwd):
    """Merge CLI `--cvec-*`, config `control_vector`, GGUF metadata, and `mg_profile` for MG startup."""
    cv_cli = dict(cvec_cli) if isinstance(cvec_cli, dict) else (
        dict(cfg.get("_cli_cvec")) if isinstance(cfg.get("_cli_cvec"), dict) else {}
    )
    cv_cfg = cfg.get("control_vector") if isinstance(cfg.get("control_vector"), dict) else {}

    en_cli = _parse_optional_bool(cv_cli.get("enabled"))
    en_cfg = _parse_optional_bool(cv_cfg.get("enabled"))
    if en_cli is not None:
        enabled = en_cli
    elif en_cfg is not None:
        enabled = en_cfg
    else:
        enabled = init_prof in ("strict_guard", "creative")

    if not enabled:
        return {"enabled": False}

    raw_path = str(cv_cli.get("path") or cv_cfg.get("path") or "").strip()
    eff_path = ""
    if raw_path:
        p = Path(raw_path)
        if not p.is_absolute() and (cwd / p).is_file():
            p = (cwd / p).resolve()
        eff_path = str(p)
    else:
        for key in (init_prof, "creative", "strict_guard"):
            cand = cvec_files.get(key)
            if cand and Path(cand).is_file():
                eff_path = str(cand)
                break
        if not eff_path and cvec_dir:
            cd = Path(cvec_dir)
            if cd.is_dir():
                for fname in ("mg_creative_project_orth_be.gguf", "mg_strict_guard_additive_rms.gguf"):
                    cand = cd / fname
                    if cand.is_file():
                        eff_path = str(cand)
                        break
                if not eff_path:
                    for cand in sorted(cd.glob("mg*.gguf")):
                        if cand.is_file():
                            eff_path = str(cand)
                            break

    gguf_meta = mg_prof.inspect_mg_cvec_gguf_metadata(eff_path) if eff_path else {}

    raw_mode = cv_cli.get("mode") or cv_cfg.get("mode")
    norm_mode = mg_prof.normalize_mg_cvec_mode(raw_mode) if raw_mode else None
    if norm_mode not in ("additive_rms", "project_orth"):
        norm_mode = gguf_meta.get("mode")
    if norm_mode not in ("additive_rms", "project_orth"):
        norm_mode = "additive_rms" if init_prof == "strict_guard" else "project_orth"

    eff_target = gguf_meta.get("apply_target") or "block_end"
    if norm_mode == "additive_rms":
        eff_target = "block_end"

    raw_scale = cv_cli.get("default_scale") if "default_scale" in cv_cli else (
        cv_cli.get("scale") if "scale" in cv_cli else (
            cv_cfg.get("default_scale") if "default_scale" in cv_cfg else cv_cfg.get("scale")
        )
    )
    if raw_scale is not None:
        eff_scale = float(raw_scale)
    elif "recommended_scale" in gguf_meta:
        eff_scale = float(gguf_meta["recommended_scale"])
    else:
        eff_scale = 0.35 if norm_mode == "additive_rms" else 1.0

    layer_pair = _parse_mg_cvec_layers(cv_cli.get("layers")) or _parse_mg_cvec_layers(cv_cfg.get("layers"))
    if layer_pair is None and "layer_start" in gguf_meta and "layer_end" in gguf_meta:
        layer_pair = _parse_mg_cvec_layers((gguf_meta["layer_start"], gguf_meta["layer_end"]))
    if layer_pair is None:
        layer_pair = (20, 42) if norm_mode == "additive_rms" else (8, 46)

    raw_rank = gguf_meta.get("rank")
    eff_rank = max(1, min(6, int(raw_rank))) if isinstance(raw_rank, int) and raw_rank >= 1 else 1

    payload = {
        "enabled": True,
        "profile": init_prof,
        "mode": norm_mode,
        "target": eff_target,
        "scale": eff_scale,
        "first_layer": layer_pair[0],
        "last_layer": layer_pair[1],
        "max_rank": eff_rank,
    }
    if eff_path:
        payload["file"] = eff_path
    return payload


def _build_mg_service(cfg, engine_kind="architec", tokenizer=None, keepwarm=None, cvec_cli=None, api_key=None, ephemeral=None, max_context=None):
    """Build a Service backed by ArcHitecture-MG (`architec-mg.exe --serve` or `MockMgEngine`)."""
    eph = resolve_ephemeral(ephemeral if ephemeral is not None else cfg.get("_cli_ephemeral"), cfg)
    mctx = int(max_context or cfg.get("_cli_max_context") or cfg.get("max_context") or 32768)
    cwd = Path(cfg.get("cwd") or ".")
    model_path = cfg.get("model") or ""
    tdir = tokenizer or cfg.get("tokenizer")
    if isinstance(tdir, MgBpeTokenizer):
        tok = tdir
    elif tdir and Path(str(tdir)).is_dir() and (Path(str(tdir)) / "mg_tokenizer_meta.json").exists():
        tok = MgBpeTokenizer.from_cache(tdir)
    elif tdir and Path(str(tdir)).is_file():
        tok = MgBpeTokenizer.from_gguf(tdir)
    elif model_path and Path(str(model_path)).is_file():
        tok = MgBpeTokenizer.from_gguf(model_path)
    else:
        raise ValueError("ArcHitecture-MG requires a valid `model` GGUF or `tokenizer` cache")

    tmpl = cc.ChatTemplateWrapper(None)
    name = cfg.get("model_name") or "architec-mg-30b"
    kw = cfg.get("keepwarm") if keepwarm is None else keepwarm
    kw = 25.0 if kw is True else (float(kw) if kw else 0.0)
    api_key = resolve_api_key(api_key, cfg)
    ka = KeepAwake.create(cfg.get("prevent_sleep") is True)
    init_prof = str(cfg.get("mg_profile") or "standard")
    cvec_dir = cfg.get("cvec_dir") or (str(Path(model_path).parent) if model_path else None)
    cvec_files = cfg.get("cvec_files") if isinstance(cfg.get("cvec_files"), dict) else {}

    if engine_kind == "mock":
        eng = mg_ipc.MockMgEngine(
            tok,
            ctx=mctx,
            dflash_enabled=bool(cfg.get("dflash")),
            draft_gear=str(cfg.get("draft_gear") or "auto"),
        )
    else:
        exe = cfg.get("exe") or "architec-mg.exe"
        if not os.path.isabs(exe) and (cwd / exe).exists():
            exe = str(cwd / exe)
        job = WinJob()
        dflash_path = cfg.get("dflash") or None
        if dflash_path and not Path(str(dflash_path)).is_file():
            dflash_path = None
        eng = mg_ipc.MgEngine(
            exe=exe,
            model_path=model_path,
            mmproj_path=cfg.get("mmproj"),
            dflash_path=dflash_path,
            draft_gear=str(cfg.get("draft_gear") or "auto"),
            max_ctx=mctx,
            prefill_chunk=int(cfg.get("prefill_chunk") or 1024),
            image_max_tokens=int(cfg.get("image_max_tokens") or 4096),
            extra_args=list(cfg.get("args") or ()),
            env=cfg.get("env"),
            cwd=str(cwd) if cfg.get("cwd") else None,
            winjob=job,
        )

    cvec_mgr = mg_ipc.MgControlVectorManager(
        eng,
        initial_profile=init_prof,
        cvec_dir=cvec_dir,
        cvec_files=cvec_files,
    )
    startup_cvec = _resolve_mg_startup_cvec(cfg, cvec_cli, init_prof, cvec_dir, cvec_files, cwd)
    if startup_cvec.get("enabled"):
        st_cv = cvec_mgr.update_runtime(startup_cvec, getattr(eng, "info", None))
        print(
            "[architec-mg] startup cvec active: mode=%s target=%s scale=%.3f layers=%d..%d rank=%d file=%s"
            % (
                st_cv["mode"],
                st_cv["target"],
                st_cv["scale"],
                st_cv["first_layer"],
                st_cv["last_layer"],
                st_cv["max_rank"],
                st_cv["loaded_file"],
            ),
            flush=True,
        )
    elif cvec_mgr.status(getattr(eng, "info", None)).get("enabled"):
        cvec_mgr.update_runtime({"enabled": False}, getattr(eng, "info", None))

    return Service(
        eng,
        tok,
        tmpl,
        model_name=name,
        vision=None,
        keepwarm=kw,
        default_max_tokens=int(cfg.get("default_max_tokens", 4096)),
        keep_awake=ka,
        cvec_cfg=cvec_mgr,
        api_key=api_key,
        ephemeral=eph,
        protocol="muse_glimmer",
        default_temperature=cfg.get("default_temperature", DEFAULT_MG_SAMPLING["temperature"]),
        default_reasoning_effort=cfg.get("default_reasoning_effort", DEFAULT_MG_REASONING_EFFORT),
    )


def build_service(cfg, engine_kind="architec", tokenizer=None, keepwarm=None, lang_guard_mode=None, cvec_cli=None, api_key=None, lang_guard_think=None, ephemeral=None, max_context=None):
    """engine_kind: "architec" (default; "strata" is a silently accepted legacy alias) starts ArchitecEngine; "mock" starts no child."""
    if mg_ipc.is_mg_config(cfg):
        return _build_mg_service(
            cfg,
            engine_kind=engine_kind,
            tokenizer=tokenizer,
            keepwarm=keepwarm,
            cvec_cli=cvec_cli,
            api_key=api_key,
            ephemeral=ephemeral,
            max_context=max_context,
        )
    eph = resolve_ephemeral(ephemeral if ephemeral is not None else cfg.get("_cli_ephemeral"), cfg)
    mctx = max_context if max_context is not None else cfg.get("_cli_max_context")
    if mctx is not None:
        if isinstance(mctx, bool) or int(mctx) < 1024:
            raise ValueError(f"--max-context must be an integer >= 1024, not {mctx!r}")
        mctx = int(mctx)
    tdir = tokenizer or cfg.get("tokenizer")
    root = Path(__file__).resolve().parents[2]
    cwd = Path(cfg.get("cwd") or ".")
    cs = cfg.get("conversation_save")
    conv_dir = None
    if not eph and isinstance(cs, str) and cs.strip():
        conv_dir = str(Path(cs) if os.path.isabs(cs) else (cwd / cs))
    tok = cc.load_tokenizer(tdir, search_roots=[root, cwd, Path.cwd()])
    tmpl = cc.ChatTemplateWrapper(tdir)
    kw = cfg.get("keepwarm") if keepwarm is None else keepwarm
    kw = 25.0 if kw is True else (float(kw) if kw else 0.0)
    name = cfg.get("model_name") or "default"
    lg_cli = lang_guard_mode if lang_guard_mode is not None else cfg.get("_cli_lang_guard")
    lg_think = lang_guard_think if lang_guard_think is not None else cfg.get("_cli_lang_guard_think")
    lg_cfg = lg.LangGuardConfig.from_dict(cfg.get("lang_guard"), cli_mode=lg_cli, cli_think=lg_think)
    cv_cli = cvec_cli if cvec_cli is not None else cfg.get("_cli_cvec")
    cvec_cfg = cv.resolve_cvec_config(cfg, list(cfg.get("args", [])), env=cfg.get("env"), cli_overrides=cv_cli, repo_root=root)
    api_key = resolve_api_key(api_key, cfg)
    tns_default = resolve_default_top_nsigma(cfg.get("_cli_top_nsigma"), cfg)
    def_temp = resolve_default_temperature(cfg.get("_cli_default_temperature"), cfg)
    def_en_think = resolve_default_enable_thinking(cfg.get("_cli_default_enable_thinking"), cfg)
    def_r_effort = resolve_default_reasoning_effort(cfg.get("_cli_default_reasoning_effort"), cfg)
    # M5-specific 3-stage behavior profile (standard / creative / reasoning)
    raw_m5_prof = cfg.get("_cli_m5_behavior_profile")
    if raw_m5_prof is None:
        raw_m5_prof = cfg.get("m5_behavior_profile")
    m5_prof = m5.resolve_m5_behavior_profile(raw_m5_prof)
    raw_m5_clean = cfg.get("_cli_m5_clean_system_prompt")
    if raw_m5_clean is None:
        raw_m5_clean = cfg.get("m5_clean_system_prompt")
    m5_clean_sys = None if raw_m5_clean is None else bool(raw_m5_clean)

    rbt = cfg.get("_cli_reasoning_budget_tokens")
    if rbt is None:
        rbt = cfg.get("reasoning_budget_tokens")
    if rbt is None and m5_prof is not None:
        rbt = int(m5.get_m5_behavior_profile_spec(m5_prof)["reasoning_budget_tokens"])
    if isinstance(rbt, float) and rbt.is_integer():
        rbt = int(rbt)
    if rbt is not None and (isinstance(rbt, bool) or not isinstance(rbt, int) or rbt < 0):
        raise ValueError(f'"reasoning_budget_tokens" must be an integer >= 0, not {rbt!r}')
    mtf = cfg.get("_cli_max_think_frac")
    mtf_explicit = (mtf is not None) or (cfg.get("max_think_frac") is not None)
    if mtf is None:
        mtf = cfg.get("max_think_frac")
    if mtf is None:
        mtf = float(m5.get_m5_behavior_profile_spec(m5_prof)["max_think_frac"]) if m5_prof is not None else 0.75
    mtf = float(mtf)
    if mtf < 0.0 or mtf > 1.0:
        raise ValueError(f'"max_think_frac" must be in [0.0, 1.0], not {mtf!r}')
    rbt = int(rbt or 0)
    if def_temp is None and m5_prof is not None:
        def_temp = float(m5.get_m5_behavior_profile_spec(m5_prof)["default_temperature"])
    if m5_clean_sys is None and m5_prof is not None:
        m5_clean_sys = bool(m5.get_m5_behavior_profile_spec(m5_prof)["m5_clean_system_prompt"])
    eff_env = dict(cfg.get("env") or {}) if isinstance(cfg.get("env"), dict) else ({} if eph else cfg.get("env"))
    if eph and isinstance(eff_env, dict):
        eff_env["ARCHI_EPHEMERAL"] = "1"
        eff_env.pop("ARCHI_CONVERSATION_SAVE", None)
        eff_env.pop("ARCHI_ROUTING_OUT", None)
    ka = KeepAwake.create(cfg.get("prevent_sleep") is True)
    if ds41.is_deepseek41_model(tok, tmpl, cfg):
        proto = "deepseek41"
    elif m5.is_m5_model(tok, tmpl, cfg):
        proto = "mistral5"
    else:
        proto = cfg.get("protocol")
    if proto == "mistral5" and m5_prof == "creative":
        cv_raw = cfg.get("control_vector") if isinstance(cfg.get("control_vector"), dict) else {}
        if "enabled" not in cv_raw and (not isinstance(cv_cli, dict) or cv_cli.get("enabled") is None):
            cv_auto_cli = dict(cv_cli or {}, enabled=True)
            if "default_scale" not in cv_raw and cv_auto_cli.get("default_scale") is None:
                cv_auto_cli["default_scale"] = float(m5.get_m5_behavior_profile_spec("creative")["cvec_default_scale"])
            try:
                cvec_cfg = cv.resolve_cvec_config(cfg, list(cfg.get("args", [])), env=eff_env, cli_overrides=cv_auto_cli, repo_root=root)
                cv_cli = cv_auto_cli
            except ValueError:
                pass
    if engine_kind == "mock":
        mock_ctx = mctx if mctx is not None else 8192
        mock_vis = None if proto == "mistral5" else MockVision()
        return Service(MockEngine(tok, ctx=mock_ctx), tok, tmpl, name, mock_vis, kw,
                       int(cfg.get("default_max_tokens", 4096)), rbt, ka,
                       lang_guard_cfg=lg_cfg, engine_env=eff_env, cvec_cfg=cvec_cfg,
                       conversation_save_dir=conv_dir, api_key=api_key, top_nsigma_default=tns_default,
                       ephemeral=eph, protocol=proto, default_temperature=def_temp,
                       default_enable_thinking=def_en_think, max_think_frac=mtf,
                       default_reasoning_effort=def_r_effort,
                       m5_behavior_profile=m5_prof, m5_clean_system_prompt=m5_clean_sys,
                       explicit_max_think_frac=mtf_explicit)
    job = WinJob()
    raw_args = list(cfg.get("args", []))
    if mctx is not None:
        raw_args = set_or_replace_arg(raw_args, "--max-context", str(mctx))
    if eph:
        args = cv.control_vector_args(cfg, raw_args, env=eff_env, cli_overrides=cv_cli, repo_root=root, resolved_cvec=cvec_cfg)
        args = scrub_ephemeral_engine_args(args)
    elif proto == "mistral5":
        # M5 uses JSON expert profiles and does not support --conversation-save / --expert-profile-save.
        args = cv.control_vector_args(cfg, raw_args, env=eff_env, cli_overrides=cv_cli, repo_root=root, resolved_cvec=cvec_cfg)
    else:
        args = conversation_save_args(cfg, raw_args)
        args = learned_profile_args(cfg, args)
        args = cv.control_vector_args(cfg, args, env=eff_env, cli_overrides=cv_cli, repo_root=root, resolved_cvec=cvec_cfg)
    v = None if proto == "mistral5" else cfg.get("vision")
    if isinstance(v, dict) and v.get("exe") and "--vision" not in args:
        args.append("--vision")
    eff_log = None if eph else cfg.get("log")
    eng = ArchitecEngine(cfg["exe"], args, cwd=cfg.get("cwd"), log=eff_log, env=eff_env,
                         ready_timeout_s=float(cfg.get("ready_timeout_s", 900)), winjob=job)
    vis = None
    try:
        if isinstance(v, dict) and v.get("exe"):
            def _vp(p):
                if isinstance(p, (list, tuple)):
                    return [str(x) for x in p]
                return str(Path(p) if os.path.isabs(str(p)) else (cwd / str(p)).resolve())
            sync_vis = bool(cfg.get("vision_sync_startup")) or get_env_layered("ARCHI_VISION_SYNC_STARTUP", os.environ, eff_env) == "1"
            vis_defer = None if sync_vis else (threading.Event() if eph else eng.ready)
            vis_cache_max = 0 if eph else int(v.get("cache_max", 64))
            vis_model = _vp(v["model"]) if v.get("model") else ""
            vis = ResidentVision(_vp(v["exe"]), _vp(v["mmproj"]), vis_model, v.get("gpu"), v.get("gpu_pci"),
                                 v.get("threads"), v.get("max_tokens"), v.get("min_tokens"), env=eff_env,
                                 log=eff_log, winjob=job, async_ready=not sync_vis,
                                 defer_until=vis_defer,
                                 cache_max=vis_cache_max, encode_timeout=v.get("encode_timeout_s"),
                                 ephemeral=eph)
    except Exception:
        if ka is not None:
            ka.close()
        eng.close()
        job.close()
        raise
    if rbt > 0:
        print(f"[architec] thinking budget: {rbt} tokens (reasoning_budget_tokens)", flush=True)
    svc = Service(eng, tok, tmpl, name, vis, kw, int(cfg.get("default_max_tokens", 4096)), rbt, ka,
                  lang_guard_cfg=lg_cfg, engine_env=eff_env, cvec_cfg=cvec_cfg,
                  conversation_save_dir=conv_dir, api_key=api_key, top_nsigma_default=tns_default,
                  ephemeral=eph, protocol=proto, default_temperature=def_temp,
                  default_enable_thinking=def_en_think, max_think_frac=mtf,
                  default_reasoning_effort=def_r_effort,
                  m5_behavior_profile=m5_prof, m5_clean_system_prompt=m5_clean_sys,
                  explicit_max_think_frac=mtf_explicit)
    svc.winjob = job
    return svc


def _start_shutdown_event_watcher(srv):
    """If ARCHI_SHUTDOWN_EVENT is set on Windows (GUI launcher), cleanly shut down HTTP server when signaled."""
    ev_name = os.environ.get("ARCHI_SHUTDOWN_EVENT", "").strip()
    if os.name != "nt" or not ev_name:
        return None
    stop_watch = threading.Event()

    def _watch():
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenEventW.restype = wintypes.HANDLE
            k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            SYNCHRONIZE = 0x00100000
            h = k32.OpenEventW(SYNCHRONIZE, False, ev_name)
            if not h:
                return
            try:
                while not stop_watch.is_set():
                    rc = k32.WaitForSingleObject(h, 250)
                    if rc == 0:  # WAIT_OBJECT_0
                        srv.shutdown()
                        return
            finally:
                k32.CloseHandle(h)
        except Exception:
            pass

    threading.Thread(target=_watch, daemon=True, name="own-shutdown-watch").start()
    return stop_watch


def main(argv=None):
    disable_console_quick_edit()   # Phase E1-B: a click into the console must not freeze the engine
    ap = argparse.ArgumentParser(description="own minimal OpenAI-compatible serve layer")
    ap.add_argument("--engine", choices=["architec", "strata", "mock"], default="architec",
                    help="architec (default) or mock; 'strata' is accepted silently for compatibility")
    ap.add_argument("--config")
    ap.add_argument("--port", type=int)
    ap.add_argument("--host")
    ap.add_argument("--tokenizer")
    ap.add_argument("--keepwarm-s", type=float)
    ap.add_argument("--lang-guard", choices=["off", "auto", "ja", "ja-soft", "ja-hard"], default=None)
    ap.add_argument("--lang-guard-think", action="store_true", default=None,
                    help="also apply the language guard inside <think> (default: exempt thinking)")
    ap.add_argument("--cvec-path", default=None)
    ap.add_argument("--cvec-preset", choices=["auto", "off"], default=None,
                    help="auto-discover matching 2560d/2048d Control Vector GGUF when enabled without --cvec-path")
    ap.add_argument("--cvec-enabled", choices=["off", "on"], default=None)
    ap.add_argument("--cvec-scale", type=float, default=None)
    ap.add_argument("--cvec-scale2", type=float, default=None,
                    help="independent second-axis scale for a rank-2 control vector (default: linked to --cvec-scale)")
    ap.add_argument("--cvec-mode", choices=["project", "add"], default=None)
    ap.add_argument("--cvec-dir", default=None)
    ap.add_argument("--cvec-layers", default=None)
    ap.add_argument("--api-key", default=None, help="require this key (Bearer / X-API-Key); default: ARCHI_API_KEY or off")
    ap.add_argument("--top-nsigma", type=float, default=None,
                    help="default Top-n-sigma for requests that do not set top_nsigma (<= 0: off); default: config / ARCHI_TOP_NSIGMA / off")
    ap.add_argument("--default-temperature", default=None,
                    help="default temperature [0.0..2.0] or 'auto' when requests omit temperature")
    ap.add_argument("--reasoning-budget-tokens", type=int, default=None,
                    help="default thinking token budget (0: unlimited)")
    ap.add_argument("--max-think-frac", type=float, default=None,
                    help="default thinking budget fraction of max_tokens for M5 (default 0.75, 0 disables)")
    ap.add_argument("--default-enable-thinking", choices=["auto", "on", "off"], default=None,
                    help="default enable_thinking when requests omit it (off: disable thinking)")
    ap.add_argument("--default-reasoning-effort", choices=["auto", "none", "low", "medium", "high", "max"], default=None,
                    help="default reasoning_effort when requests omit it (M5 instant reply: none)")
    ap.add_argument("--m5-behavior-profile", choices=["auto", "standard", "creative", "reasoning"], default=None,
                    help="M5 behavior profile: standard (balanced) | creative (Creative Uncensored) | reasoning (Deep STEM)")
    ap.add_argument("--m5-clean-system-prompt", choices=["auto", "on", "off"], default=None,
                    help="M5 clean system prompt mode (on: suppress generic boilerplate assistant system prompts)")
    ap.add_argument("--max-context", type=int, default=None,
                    help="override engine --max-context tokens (e.g. 65536 for 64K)")
    ap.add_argument("--ephemeral", dest="ephemeral", action="store_true", default=None,
                    help="confidential zero-disk mode: 0 B logs/conversations/learned profile on disk + exit zero-clear")
    ap.add_argument("--no-ephemeral", dest="ephemeral", action="store_false",
                    help="disable ephemeral mode when enabled in config or ARCHI_EPHEMERAL")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}
    if a.top_nsigma is not None:
        cfg = dict(cfg, _cli_top_nsigma=a.top_nsigma)
    if a.default_temperature is not None:
        cfg = dict(cfg, _cli_default_temperature=a.default_temperature)
    if a.reasoning_budget_tokens is not None:
        cfg = dict(cfg, _cli_reasoning_budget_tokens=a.reasoning_budget_tokens)
    if a.max_think_frac is not None:
        cfg = dict(cfg, _cli_max_think_frac=a.max_think_frac)
    if a.default_enable_thinking is not None:
        cfg = dict(cfg, _cli_default_enable_thinking=a.default_enable_thinking)
    if a.default_reasoning_effort is not None:
        cfg = dict(cfg, _cli_default_reasoning_effort=a.default_reasoning_effort)
    if a.m5_behavior_profile is not None:
        cfg = dict(cfg, _cli_m5_behavior_profile=a.m5_behavior_profile)
    if a.m5_clean_system_prompt is not None:
        if a.m5_clean_system_prompt in ("on", "off"):
            cfg = dict(cfg, _cli_m5_clean_system_prompt=(a.m5_clean_system_prompt == "on"))
    if a.ephemeral is not None:
        cfg = dict(cfg, _cli_ephemeral=a.ephemeral)
    if a.max_context is not None:
        cfg = dict(cfg, _cli_max_context=a.max_context)
    if a.lang_guard is not None:
        cfg = dict(cfg)
        cfg["_cli_lang_guard"] = a.lang_guard
    if a.lang_guard_think:
        cfg = dict(cfg)
        cfg["_cli_lang_guard_think"] = True
    cvec_cli = {
        k: v
        for k, v in (
            ("path", a.cvec_path),
            ("preset", a.cvec_preset),
            ("enabled", a.cvec_enabled),
            ("default_scale", a.cvec_scale),
            ("default_scale2", a.cvec_scale2),
            ("mode", a.cvec_mode),
            ("dir", a.cvec_dir),
            ("layers", a.cvec_layers),
        )
        if v is not None
    }
    if cvec_cli:
        cfg = dict(cfg)
        cfg["_cli_cvec"] = cvec_cli
    if a.api_key is not None:
        cfg = dict(cfg, api_key=a.api_key)          # CLI wins over config/env (resolve_api_key)
    svc = build_service(cfg, a.engine, a.tokenizer, a.keepwarm_s)
    host, port = a.host or cfg.get("host") or "127.0.0.1", a.port if a.port is not None else int(cfg.get("port", 8080))
    srv = OwnServer((host, port), svc)
    watch_stop = _start_shutdown_event_watcher(srv)
    print("ready: http://%s:%d" % (host, srv.server_address[1]), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if watch_stop is not None:
            watch_stop.set()
        srv.server_close()
        svc.close()


if __name__ == "__main__":
    main()
