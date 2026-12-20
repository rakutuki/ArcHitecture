# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""ArcHitecture-MG subprocess IPC (`architec-mg.exe --serve`) and Zero-Regraph 4-profile CVec manager.

Zero external dependencies (pure Python stdlib). Images are passed in-memory via `IMG_B64` (or read
directly via `IMG_PATH`) so zero `%TEMP%\\vis-*` directories or `.sve` files are ever created.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .mg_profiles import (
    DEFAULT_PROFILE_NAME,
    MG_PROFILES,
    get_mg_profile,
    list_mg_profiles,
    resolve_cvec_payload,
)


def is_mg_config(cfg: Optional[Mapping[str, Any]] = None, protocol: Optional[str] = None) -> bool:
    proto = str(protocol or (cfg.get("protocol") if isinstance(cfg, Mapping) else "") or "").strip().lower()
    if proto in ("muse_glimmer", "muse-glimmer", "muse_glimmer_1_5", "mg", "architec-mg", "architec_mg"):
        return True
    if isinstance(cfg, Mapping):
        exe = str(cfg.get("exe") or "").lower()
        if "architec-mg" in exe or "architec_mg" in exe:
            return True
        mname = str(cfg.get("model_name") or "").lower()
        if "muse-glimmer" in mname or "architec-mg" in mname:
            return True
    return False


def _load_image_bytes(source: str) -> bytes:
    """Resolve data: URL / file:// URL / local path into raw encoded image bytes (zero temp files)."""
    if source.startswith("data:"):
        head, _, payload = source.partition(",")
        if ";base64" in head:
            return base64.b64decode(payload)
        return payload.encode("latin-1")
    p = source[7:] if source.lower().startswith("file://") else source
    if p.startswith("/") and len(p) > 2 and p[2] == ":":
        p = p[1:]
    if p.startswith("\\\\") or p.startswith("//"):
        raise ValueError("network image paths are not allowed")
    if source.lower().startswith(("http://", "https://")):
        raise ValueError("remote image URLs are not supported")
    data = Path(p).read_bytes()
    if not data:
        raise ValueError(f"empty image: {source}")
    return data


class MgEngine:
    """Persistent `architec-mg.exe --serve` child process wrapper with Zero-Regraph CVec & Vision IPC."""

    def __init__(
        self,
        exe: str,
        model_path: str,
        *,
        mmproj_path: Optional[str] = None,
        dflash_path: Optional[str] = None,
        draft_gear: str = "auto",
        max_ctx: int = 32768,
        prefill_chunk: int = 512,
        image_max_tokens: int = 4096,
        cvec_path: Optional[str] = None,
        cvec_mode: str = "off",
        cvec_target: str = "block_end",
        cvec_layers: str = "20-42",
        cvec_scale: float = 0.0,
        cvec_max_rank: int = 1,
        extra_args: Sequence[str] = (),
        env: Optional[Mapping[str, str]] = None,
        cwd: Optional[str] = None,
        winjob: Any = None,
        ready_timeout_s: float = 300.0,
    ) -> None:
        self.exe = str(exe)
        self.model_path = str(model_path)
        self.mmproj_path = str(mmproj_path) if mmproj_path else None
        self.dflash_path = str(dflash_path) if dflash_path else None
        self.draft_gear = str(draft_gear or "auto").strip().lower()
        self.max_ctx = int(max_ctx)
        self.max_context = self.max_ctx
        self.known_ctx = self.max_ctx
        self.prefill_tok_s_mean = 0.0
        self.ready = threading.Event()
        self.info: Dict[str, Any] = {
            "version": "architec-mg-1.15.0",
            "model": "architec-mg-30b",
            "context": self.max_ctx,
            "max_context": self.max_ctx,
            "images": bool(self.mmproj_path),
            "dflash": bool(self.dflash_path),
            "draft_gear": self.draft_gear,
            "vocab": 202048,
            "vram_free_mib": 0,
            "graph_records": 0,
            "verify_graph_records": 0,
        }
        self._lock = threading.Lock()
        self.dead: Optional[str] = None
        self._closed = False

        cmd = [
            self.exe,
            "--serve",
            "--model",
            self.model_path,
            "--ctx",
            str(self.max_ctx),
            "--prefill-chunk",
            str(int(prefill_chunk)),
            "--image-max-tokens",
            str(int(image_max_tokens)),
        ]
        if self.mmproj_path:
            cmd += ["--mmproj", self.mmproj_path]
        if self.dflash_path:
            cmd += ["--dflash", self.dflash_path, "--draft-gear", self.draft_gear]
        if cvec_path and cvec_mode != "off":
            cmd += [
                "--cvec", str(cvec_path),
                "--cvec-mode", str(cvec_mode),
                "--cvec-target", str(cvec_target),
                "--cvec-layers", str(cvec_layers),
                "--cvec-scale", f"{float(cvec_scale):.4f}",
                "--cvec-max-rank", str(int(cvec_max_rank)),
            ]
        cmd += [str(a) for a in extra_args]

        proc_env = None if env is None else {**os.environ, **{str(k): str(v) for k, v in env.items()}}
        cflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if (os.name == "nt" and os.environ.get("ARCHI_NO_WINDOW") == "1")
            else 0
        )
        self.proc = subprocess.Popen(
            cmd,
            cwd=cwd or None,
            env=proc_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=cflags,
        )
        if winjob is not None:
            try:
                winjob.add(self.proc)
            except Exception:
                pass
        self._await_ready(ready_timeout_s)

    def _await_ready(self, timeout_s: float) -> None:
        assert self.proc.stdout is not None
        t0 = time.monotonic()
        line = self.proc.stdout.readline()
        if not line or not line.startswith("READY "):
            err_tail = ""
            try:
                if self.proc.stderr:
                    err_tail = self.proc.stderr.read()[-1000:]
            except Exception:
                pass
            self.dead = f"architec-mg failed to start: ready={line!r} err={err_tail}"
            raise RuntimeError(self.dead)
        for kv in line[6:].strip().split():
            k, _, v = kv.partition("=")
            if k == "version":
                self.info["version"] = v
            elif k in ("vocab", "ctx", "vram_free_mib"):
                try:
                    self.info[k] = int(v)
                    if k == "ctx":
                        self.info["context"] = int(v)
                        self.info["max_context"] = int(v)
                except ValueError:
                    pass
            elif k == "vision":
                self.info["images"] = (v == "1")
            elif k == "dflash":
                self.info["dflash"] = (v == "1")
            elif k == "draft_gear":
                self.info["draft_gear"] = v
        self.ready.set()
        _ = time.monotonic() - t0

    def is_ready(self) -> bool:
        return self.dead is None and self.proc.poll() is None

    def alive(self) -> bool:
        return self.is_ready()

    def stop(self) -> None:
        self.close()

    def set_draft_gear(self, gear: str) -> Dict[str, Any]:
        g = str(gear or "auto").strip().lower()
        if g not in ("auto", "off", "k4", "k7"):
            raise ValueError(f"unsupported draft_gear: {gear!r}")
        self.draft_gear = g
        self.info["draft_gear"] = g
        return {"ok": True, "draft_gear": g}

    def ping(self) -> Dict[str, Any]:
        with self._lock:
            if not self.is_ready():
                raise RuntimeError(self.dead or "architec-mg process exited")
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write("PING\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp.startswith("PONG"):
                raise RuntimeError(f"PING failed: {resp!r}")
            for kv in resp[5:].split():
                k, _, v = kv.partition("=")
                try:
                    self.info[k] = int(v)
                except ValueError:
                    pass
            return dict(self.info)

    def cvec_load(
        self,
        mode: str,
        target: str,
        first_layer: int,
        last_layer: int,
        scale: float,
        max_rank: int,
        path: str,
    ) -> Dict[str, Any]:
        with self._lock:
            if not self.is_ready():
                raise RuntimeError(self.dead or "architec-mg process exited")
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(
                f"CVEC_LOAD {mode} {target} {int(first_layer)} {int(last_layer)} {float(scale):.4f} {int(max_rank)} {path}\n"
            )
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp.startswith("OK "):
                raise RuntimeError(f"CVEC_LOAD failed: {resp}")
            m_gr = re.search(r"graph_records=(\d+)", resp)
            if m_gr:
                self.info["graph_records"] = int(m_gr.group(1))
            return {"ok": True, "raw": resp, "graph_records": self.info.get("graph_records", 0)}

    def cvec_set(
        self,
        mode: str,
        target: str,
        first_layer: int,
        last_layer: int,
        scale: float,
        max_rank: int,
    ) -> Dict[str, Any]:
        with self._lock:
            if not self.is_ready():
                raise RuntimeError(self.dead or "architec-mg process exited")
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(
                f"CVEC_SET {mode} {target} {int(first_layer)} {int(last_layer)} {float(scale):.4f} {int(max_rank)}\n"
            )
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp.startswith("OK "):
                raise RuntimeError(f"CVEC_SET failed: {resp}")
            m_gr = re.search(r"graph_records=(\d+)", resp)
            if m_gr:
                self.info["graph_records"] = int(m_gr.group(1))
            return {"ok": True, "raw": resp, "graph_records": self.info.get("graph_records", 0)}

    def set_draft_gear(self, gear: str) -> Dict[str, Any]:
        g = str(gear or "auto").strip().lower()
        if g not in ("auto", "off", "k4", "k7"):
            raise ValueError(f"unsupported draft_gear: {gear!r} (expected auto|off|k4|k7)")
        with self._lock:
            if not self.is_ready():
                raise RuntimeError(self.dead or "architec-mg process exited")
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(f"DRAFT_GEAR {g}\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp.startswith("OK "):
                raise RuntimeError(f"DRAFT_GEAR failed: {resp}")
            self.draft_gear = g
            self.info["draft_gear"] = g
            return {"ok": True, "draft_gear": g, "raw": resp}

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        image_sources: Sequence[str] = (),
        cancel: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[str, Any]]:
        """Yield ('tok', token_id) and final ('done', meta_dict) from architec-mg --serve."""
        encoded_b64: List[str] = []
        for src in image_sources:
            raw = _load_image_bytes(src)
            encoded_b64.append(base64.b64encode(raw).decode("ascii"))

        with self._lock:
            if not self.is_ready():
                raise RuntimeError(self.dead or "architec-mg process exited")
            assert self.proc.stdin and self.proc.stdout
            csv = ",".join(str(int(t)) for t in prompt_ids)
            self.proc.stdin.write(
                f"GEN {int(max_tokens)} {float(temperature):.4f} {float(top_p):.4f} {int(top_k)} {len(encoded_b64)} {csv}\n"
            )
            for b64 in encoded_b64:
                self.proc.stdin.write(f"IMG_B64 {b64}\n")
            self.proc.stdin.flush()

            while True:
                ln = self.proc.stdout.readline()
                if not ln:
                    self.dead = "architec-mg EOF during generation"
                    raise RuntimeError(self.dead)
                ln = ln.strip()
                if ln.startswith("TOK "):
                    tid = int(ln[4:])
                    if cancel is None or not cancel.is_set():
                        yield ("tok", tid)
                elif ln.startswith("DONE "):
                    meta: Dict[str, Any] = {}
                    for kv in ln[5:].split():
                        k, _, v = kv.partition("=")
                        try:
                            meta[k] = float(v) if "." in v else int(v)
                        except ValueError:
                            meta[k] = v
                    if "graph_records" in meta:
                        self.info["graph_records"] = int(meta["graph_records"])
                    if "verify_graph_records" in meta:
                        self.info["verify_graph_records"] = int(meta["verify_graph_records"])
                    if "vram_free_min_mib" in meta:
                        self.info["vram_free_mib"] = int(meta["vram_free_min_mib"])
                    yield ("done", meta)
                    break
                elif ln.startswith("ERR "):
                    raise RuntimeError(f"architec-mg GEN error: {ln}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.stdin and self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


class MockMgEngine:
    """Deterministic in-memory mock of MgEngine for zero-weight HTTP/SSE/Tool/Vision/CVec unit tests."""

    def __init__(self, tok: Any, *, ctx: int = 32768, dflash_enabled: bool = False, draft_gear: str = "auto") -> None:
        self.tok = tok
        self.max_ctx = int(ctx)
        self.max_context = self.max_ctx
        self.known_ctx = self.max_ctx
        self.prefill_tok_s_mean = 0.0
        self.ready = threading.Event()
        self.ready.set()
        self.draft_gear = str(draft_gear or "auto")
        self.info: Dict[str, Any] = {
            "version": "architec-mg-1.15.0-mock",
            "model": "architec-mg-30b-mock",
            "context": ctx,
            "max_context": ctx,
            "images": True,
            "dflash": bool(dflash_enabled),
            "draft_gear": self.draft_gear,
            "vocab": tok.vocab_size,
            "vram_free_mib": 14000,
            "graph_records": 1,
            "verify_graph_records": 1 if dflash_enabled else 0,
        }
        self.cvec_state: Dict[str, Any] = {
            "mode": "off",
            "target": "block_end",
            "first_layer": 20,
            "last_layer": 42,
            "scale": 0.0,
            "max_rank": 1,
            "path": "",
        }
        self.last_images: List[bytes] = []
        self.last_prompt_ids: List[int] = []
        self.canned_reply: Optional[str] = None

    def is_ready(self) -> bool:
        return True

    def alive(self) -> bool:
        return True

    def stop(self) -> None:
        return None

    def set_draft_gear(self, gear: str) -> Dict[str, Any]:
        g = str(gear or "auto").strip().lower()
        if g not in ("auto", "off", "k4", "k7"):
            raise ValueError(f"unsupported draft_gear: {gear!r}")
        self.draft_gear = g
        self.info["draft_gear"] = g
        return {"ok": True, "draft_gear": g}

    def ping(self) -> Dict[str, Any]:
        return dict(self.info)

    def cvec_load(
        self,
        mode: str,
        target: str,
        first_layer: int,
        last_layer: int,
        scale: float,
        max_rank: int,
        path: str,
    ) -> Dict[str, Any]:
        self.cvec_state.update(
            mode=mode, target=target, first_layer=first_layer, last_layer=last_layer,
            scale=scale, max_rank=max_rank, path=path,
        )
        return {"ok": True, "graph_records": self.info["graph_records"]}

    def cvec_set(
        self,
        mode: str,
        target: str,
        first_layer: int,
        last_layer: int,
        scale: float,
        max_rank: int,
    ) -> Dict[str, Any]:
        self.cvec_state.update(
            mode=mode, target=target, first_layer=first_layer, last_layer=last_layer,
            scale=scale, max_rank=max_rank,
        )
        return {"ok": True, "graph_records": self.info["graph_records"]}

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        image_sources: Sequence[str] = (),
        cancel: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[str, Any]]:
        self.last_prompt_ids = list(prompt_ids)
        self.last_images = [_load_image_bytes(s) for s in image_sources]
        prompt_txt = self.tok.decode(prompt_ids, skip_special=False)

        if self.canned_reply is not None:
            reply_txt = self.canned_reply
        elif "<atem:function_calls>" in prompt_txt and "get_weather" in prompt_txt and "<tool_output" not in prompt_txt:
            reply_txt = (
                " to=self<|message|>Calling get_weather.<|eom|>"
                '<|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
                '<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Tokyo</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls><|eot|>"
            )
        elif self.last_images:
            reply_txt = (
                f" to=self<|message|>Saw {len(self.last_images)} image(s).<|eom|>"
                f"<|start|>assistant to=user<|message|>Image OK ({len(self.last_images)} image(s), {len(self.last_images[0])} bytes).<|eot|>"
            )
        else:
            reply_txt = (
                f" to=self<|message|>mode={self.cvec_state['mode']} scale={self.cvec_state['scale']:.2f}<|eom|>"
                f"<|start|>assistant to=user<|message|>Muse Glimmer 1.5 OK (mode={self.cvec_state['mode']}, scale={self.cvec_state['scale']:.2f}).<|eot|>"
            )

        out_ids = self.tok.encode(reply_txt, parse_special=True)[:max_tokens]
        for tid in out_ids:
            if cancel is not None and cancel.is_set():
                break
            yield ("tok", tid)
        yield (
            "done",
            {
                "prompt_tokens": len(prompt_ids) + 16 * len(self.last_images),
                "generated_tokens": len(out_ids),
                "prefill_ms": 12.5,
                "decode_ms": 20.0,
                "vision_ms": 5.0 * len(self.last_images),
                "graph_used": 1,
                "graph_records": self.info["graph_records"],
                "vram_free_min_mib": self.info["vram_free_mib"],
            },
        )

    def close(self) -> None:
        return None


class MgControlVectorManager:
    """`/v1/internal/cvec` runtime manager for ArcHitecture-MG 4 profiles (Zero-Regraph)."""

    def __init__(
        self,
        engine: Any,
        *,
        initial_profile: str = DEFAULT_PROFILE_NAME,
        cvec_dir: Optional[str] = None,
        cvec_files: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._engine = engine
        self._lock = threading.RLock()
        self._cvec_dir = Path(cvec_dir) if cvec_dir else None
        self._cvec_files: Dict[str, str] = {str(k): str(v) for k, v in (cvec_files or {}).items()}
        self._loaded_file: str = ""
        spec = get_mg_profile(initial_profile)
        self._state: Dict[str, Any] = resolve_cvec_payload(spec.name)
        self._enabled: bool = (self._state["cvec_mode"] != "off")

    def _resolve_file_for(self, profile_name: str, file_override: Optional[str] = None) -> str:
        if file_override:
            return str(file_override)
        if profile_name in self._cvec_files:
            return self._cvec_files[profile_name]
        spec = get_mg_profile(profile_name)
        if spec.cvec_file_hint and self._cvec_dir is not None:
            cand = self._cvec_dir / spec.cvec_file_hint
            if cand.exists():
                return str(cand)
        return spec.cvec_file_hint

    @property
    def active_profile(self) -> str:
        return str(self._state["profile"])

    @property
    def active_reasoning_effort(self) -> str:
        return str(self._state["reasoning_effort"])

    def metrics(self, engine_info: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        return self.status(engine_info)

    def status(self, engine_info: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            return {
                "engine_family": "architec-mg",
                "enabled": self._enabled,
                "profile": self._state["profile"],
                "mode": self._state["cvec_mode"],
                "target": self._state["cvec_target"],
                "scale": self._state["cvec_scale"],
                "first_layer": self._state["cvec_first_layer"],
                "last_layer": self._state["cvec_last_layer"],
                "max_rank": self._state["cvec_max_rank"],
                "reasoning_effort": self._state["reasoning_effort"],
                "recommended_scale_max": self._state["recommended_scale_max"],
                "loaded_file": self._loaded_file,
                "graph_records": (engine_info or {}).get("graph_records", getattr(self._engine, "info", {}).get("graph_records", 0)),
                "profiles": list_mg_profiles(),
            }

    def update_runtime(self, body: Mapping[str, Any], engine_info: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ValueError("body must be a JSON object")
        with self._lock:
            prof = body.get("profile") or self._state["profile"]
            enabled_flag = body.get("enabled")
            mode_arg = body.get("mode") or body.get("cvec_mode")
            if enabled_flag is False:
                mode_arg = "off"
            scale_arg = body.get("scale") if "scale" in body else body.get("cvec_scale")
            target_arg = body.get("target") or body.get("cvec_target")
            fl_arg = body.get("first_layer") if "first_layer" in body else body.get("layer_start")
            ll_arg = body.get("last_layer") if "last_layer" in body else body.get("layer_end")
            mr_arg = body.get("max_rank") if "max_rank" in body else body.get("cvec_max_rank")

            resolved = resolve_cvec_payload(
                str(prof),
                scale=scale_arg,
                mode=mode_arg,
                target=target_arg,
                first_layer=fl_arg,
                last_layer=ll_arg,
                max_rank=mr_arg,
            )

            eff_mode = resolved["cvec_mode"]
            if eff_mode == "off":
                self._engine.cvec_set(
                    "off",
                    resolved["cvec_target"],
                    resolved["cvec_first_layer"],
                    resolved["cvec_last_layer"],
                    0.0,
                    resolved["cvec_max_rank"],
                )
                self._enabled = False
            else:
                target_file = self._resolve_file_for(resolved["profile"], body.get("file") or body.get("cvec_path"))
                if target_file and target_file != self._loaded_file:
                    self._engine.cvec_load(
                        eff_mode,
                        resolved["cvec_target"],
                        resolved["cvec_first_layer"],
                        resolved["cvec_last_layer"],
                        resolved["cvec_scale"],
                        resolved["cvec_max_rank"],
                        target_file,
                    )
                    self._loaded_file = target_file
                else:
                    self._engine.cvec_set(
                        eff_mode,
                        resolved["cvec_target"],
                        resolved["cvec_first_layer"],
                        resolved["cvec_last_layer"],
                        resolved["cvec_scale"],
                        resolved["cvec_max_rank"],
                    )
                self._enabled = True

            self._state = resolved
            return self.status(engine_info)
