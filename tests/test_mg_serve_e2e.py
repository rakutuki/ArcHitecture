# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""HTTP E2E unit tests for ArcHitecture-MG wired into `own/serve/server.py`:
  - GET /health, /metrics, /v1/models
  - POST /v1/chat/completions (non-stream + SSE stream + reasoning_effort + Tool Calling + Vision image_url)
  - GET/POST /v1/internal/cvec (4 profiles: strict_guard / standard / coding_agent / creative, Zero-Regraph)
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from own.mg import MgBpeTokenizer  # noqa: E402
from own.mg.mg_tokenizer import _BYTE_TO_UNICODE  # noqa: E402
from own.serve import server as srv  # noqa: E402

TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _make_mock_mg_tokenizer() -> MgBpeTokenizer:
    tokens = [_BYTE_TO_UNICODE[b] for b in range(256)]
    specials = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|eom|>",
        "<|eot|>",
        "<|finetune_right_pad|>",
        "<|start|>",
        "<|message|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|patch|>",
    ]
    ttypes = [1] * len(tokens) + [3] * len(specials)
    tokens.extend(specials)
    return MgBpeTokenizer(
        tokens=tokens,
        merges=(),
        token_types=ttypes,
        bos_token_id=tokens.index("<|begin_of_text|>"),
        eos_token_id=tokens.index("<|end_of_text|>"),
        eot_token_id=tokens.index("<|eot|>"),
        eom_token_id=tokens.index("<|eom|>"),
        pad_token_id=tokens.index("<|finetune_right_pad|>"),
    )


class TestMgServeE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _make_mock_mg_tokenizer()
        cfg = {
            "protocol": "muse_glimmer",
            "model_name": "architec-mg-30b",
            "max_context": 32768,
            "mg_profile": "standard",
            "draft_gear": "auto",
            "keepwarm": 0.0,
        }
        self.svc = srv.build_service(cfg, engine_kind="mock", tokenizer=self.tok)
        self.httpd = srv.OwnServer(("127.0.0.1", 0), self.svc)
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.th = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.th.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.engine.close()

    def _req(self, path: str, body=None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_health_models_metrics(self) -> None:
        st, h = self._req("/health")
        self.assertEqual(st, 200)
        self.assertTrue(h["loaded"])

        st, m = self._req("/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual(m["data"][0]["id"], "architec-mg-30b")

        st, met = self._req("/metrics")
        self.assertEqual(st, 200)
        self.assertEqual(met["runtime_control"]["mg_profile"], "standard")
        self.assertFalse(met["runtime_control"]["lang_guard_supported"])

    def test_chat_completions_non_stream_and_sse_stream(self) -> None:
        st, resp = self._req(
            "/v1/chat/completions",
            {"model": "architec-mg-30b", "messages": [{"role": "user", "content": "hello"}]},
        )
        self.assertEqual(st, 200)
        msg = resp["choices"][0]["message"]
        self.assertIn("Muse Glimmer 1.5 OK", msg["content"])
        self.assertIn("mode=off", msg.get("reasoning_content", ""))
        self.assertEqual(resp["choices"][0]["finish_reason"], "stop")

        # SSE stream test
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({
                "model": "architec-mg-30b",
                "messages": [{"role": "user", "content": "stream test"}],
                "stream": True,
                "reasoning_effort": "low",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            raw_sse = r.read().decode("utf-8")
        self.assertIn("data: [DONE]", raw_sse)
        content_chunks = []
        reasoning_chunks = []
        for line in raw_sse.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                obj = json.loads(line[6:])
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content_chunks.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_chunks.append(delta["reasoning_content"])
        self.assertIn("Muse Glimmer 1.5 OK", "".join(content_chunks))
        self.assertIn("mode=off", "".join(reasoning_chunks))

    def test_tool_calling_and_vision_image_url(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ]
        st, resp = self._req(
            "/v1/chat/completions",
            {"model": "architec-mg-30b", "messages": [{"role": "user", "content": "Tokyo weather?"}], "tools": tools},
        )
        self.assertEqual(st, 200)
        self.assertEqual(resp["choices"][0]["finish_reason"], "tool_calls")
        tcs = resp["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"city": "Tokyo"})

        # Vision multimodal data: URL (zero %TEMP%\vis-* files)
        temp_before = sorted(p.name for p in Path(tempfile.gettempdir()).glob("vis-*"))
        st, vresp = self._req(
            "/v1/chat/completions",
            {
                "model": "architec-mg-30b",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                            {"type": "text", "text": "describe image"},
                        ],
                    }
                ],
            },
        )
        self.assertEqual(st, 200)
        self.assertIn("Image OK (1 image(s)", vresp["choices"][0]["message"]["content"])
        temp_after = sorted(p.name for p in Path(tempfile.gettempdir()).glob("vis-*"))
        self.assertEqual(temp_before, temp_after)

    def test_internal_cvec_4_profiles_zero_regraph(self) -> None:
        st, c0 = self._req("/v1/internal/cvec")
        self.assertEqual(st, 200)
        self.assertEqual(c0["profile"], "standard")
        self.assertEqual([p["name"] for p in c0["profiles"]], ["strict_guard", "standard", "coding_agent", "creative"])

        # Switch strict_guard default (0.35), 0.60, 0.80
        for sc in (0.35, 0.60, 0.80):
            st, c = self._req("/v1/internal/cvec", {"profile": "strict_guard", "scale": sc})
            self.assertEqual(st, 200)
            self.assertEqual(c["mode"], "additive_rms")
            self.assertAlmostEqual(c["scale"], sc)
            self.assertEqual(c["first_layer"], 20)
            self.assertEqual(c["last_layer"], 42)
            self.assertEqual(c["graph_records"], 1)

        # Switch creative (project_orth L08..46 s=1.0)
        st, cc = self._req("/v1/internal/cvec", {"profile": "creative"})
        self.assertEqual(st, 200)
        self.assertEqual(cc["mode"], "project_orth")
        self.assertAlmostEqual(cc["scale"], 1.0)
        self.assertEqual(cc["first_layer"], 8)
        self.assertEqual(cc["last_layer"], 46)
        self.assertEqual(cc["graph_records"], 1)

        # Switch coding_agent -> CVec OFF, reasoning_effort=high
        st, ca = self._req("/v1/internal/cvec", {"profile": "coding_agent"})
        self.assertEqual(st, 200)
        self.assertEqual(ca["mode"], "off")
        self.assertEqual(ca["reasoning_effort"], "high")

        # GUI/CLI mode aliases ("project" -> "project_orth", "add" -> "additive_rms")
        st, ca_alias = self._req("/v1/internal/cvec", {"profile": "strict_guard", "mode": "add", "scale": 0.4})
        self.assertEqual(st, 200)
        self.assertEqual(ca_alias["mode"], "additive_rms")
        self.assertAlmostEqual(ca_alias["scale"], 0.4)

        st, cp_alias = self._req("/v1/internal/cvec", {"profile": "creative", "mode": "project", "scale": 1.1})
        self.assertEqual(st, 200)
        self.assertEqual(cp_alias["mode"], "project_orth")
        self.assertAlmostEqual(cp_alias["scale"], 1.1)

        # Invalid scale rejected with HTTP 400
        st, _ = self._req("/v1/internal/cvec", {"profile": "strict_guard", "scale": -0.5})
        self.assertEqual(st, 400)

    def test_startup_cvec_cli_from_gui_launcher(self) -> None:
        """GUI launcher passes --cvec-enabled on --cvec-path ... --cvec-mode project|add with mg_profile=standard."""
        from tools import import_mg_cvec_recipe as imp

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cr_path = tdp / "mg_creative_project_orth_be.gguf"
            sg_path = tdp / "mg_strict_guard_additive_rms.gguf"
            axes4 = [{l: [1.0 if d == r else 0.0 for d in range(8)] for l in range(8, 47)} for r in range(4)]
            imp.write_mg_cvec_gguf(
                cr_path, axes4,
                mode="project_orth", apply_target="block_end",
                n_layers=52, layer_start=8, layer_end=46,
                method="test", preset="creative", recommended_scale=1.0,
            )
            axes1 = [{l: [1.0 if d == 0 else 0.0 for d in range(8)] for l in range(20, 43)}]
            imp.write_mg_cvec_gguf(
                sg_path, axes1,
                mode="additive_rms", apply_target="block_end",
                n_layers=52, layer_start=20, layer_end=42,
                method="test", preset="strict_guard", recommended_scale=0.35,
            )

            base_cfg = {
                "protocol": "muse_glimmer",
                "model_name": "architec-mg-30b",
                "max_context": 32768,
                "mg_profile": "standard",
                "cvec_dir": str(tdp),
                "keepwarm": 0.0,
            }
            # 1) GUI enables CVec with creative GGUF & standard --cvec-mode project --cvec-layers 8,46
            svc_cr = srv.build_service(
                base_cfg,
                engine_kind="mock",
                tokenizer=self.tok,
                cvec_cli={
                    "enabled": "on",
                    "path": str(cr_path),
                    "mode": "project",
                    "default_scale": 1.0,
                    "layers": "8,46",
                },
            )
            st_cr = svc_cr.cvec.status()
            self.assertTrue(st_cr["enabled"])
            self.assertEqual(st_cr["mode"], "project_orth")
            self.assertAlmostEqual(st_cr["scale"], 1.0)
            self.assertEqual(st_cr["first_layer"], 8)
            self.assertEqual(st_cr["last_layer"], 46)
            self.assertEqual(st_cr["max_rank"], 4)
            self.assertEqual(st_cr["loaded_file"], str(cr_path))

            # 2) GUI enables CVec with strict_guard GGUF & --cvec-mode add
            svc_sg = srv.build_service(
                base_cfg,
                engine_kind="mock",
                tokenizer=self.tok,
                cvec_cli={
                    "enabled": "on",
                    "path": str(sg_path),
                    "mode": "add",
                    "default_scale": 0.35,
                    "layers": "20,42",
                },
            )
            st_sg = svc_sg.cvec.status()
            self.assertTrue(st_sg["enabled"])
            self.assertEqual(st_sg["mode"], "additive_rms")
            self.assertEqual(st_sg["target"], "block_end")
            self.assertAlmostEqual(st_sg["scale"], 0.35)
            self.assertEqual(st_sg["first_layer"], 20)
            self.assertEqual(st_sg["last_layer"], 42)
            self.assertEqual(st_sg["loaded_file"], str(sg_path))

            # 3) Explicit --cvec-enabled off overrides mg_profile=strict_guard
            svc_off = srv.build_service(
                dict(base_cfg, mg_profile="strict_guard"),
                engine_kind="mock",
                tokenizer=self.tok,
                cvec_cli={"enabled": "off"},
            )
            st_off = svc_off.cvec.status()
            self.assertFalse(st_off["enabled"])
            self.assertEqual(st_off["mode"], "off")

            # 4) Preset auto without path discovers mg_creative_project_orth_be.gguf in cvec_dir
            svc_auto = srv.build_service(
                base_cfg,
                engine_kind="mock",
                tokenizer=self.tok,
                cvec_cli={"enabled": "on", "preset": "auto"},
            )
            st_auto = svc_auto.cvec.status()
            self.assertTrue(st_auto["enabled"])
            self.assertEqual(st_auto["mode"], "project_orth")
            self.assertEqual(st_auto["loaded_file"], str(cr_path))

    def test_dflash_draft_gear_ipc(self) -> None:
        # Verify MockMgEngine DFlash-2 draft_gear wiring
        self.assertEqual(self.svc.engine.draft_gear, "auto")
        info = self.svc.engine.set_draft_gear("k7")
        self.assertEqual(info["draft_gear"], "k7")
        self.assertEqual(self.svc.engine.draft_gear, "k7")
        info2 = self.svc.engine.set_draft_gear("off")
        self.assertEqual(info2["draft_gear"], "off")
        info3 = self.svc.engine.set_draft_gear("auto")
        self.assertEqual(info3["draft_gear"], "auto")


if __name__ == "__main__":
    unittest.main()
