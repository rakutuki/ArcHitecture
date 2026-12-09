# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Unit tests for Phase 27 R2 Runtime Control Vector (own/serve/control_vector.py & server/IPC)."""
import io
import os
import sys
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from own.serve import bpe_tokenizer as bt
from own.serve import control_vector as cv
from own.serve import engine_ipc as ipc
from own.serve import server as srv


def _tiny_tokenizer():
    entries = [
        ("<|im_start|>", 0, 3),
        ("<|im_end|>", 1, 3),
        ("<think>", 2, 3),
        ("</think>", 3, 3),
        ("OK", 5, 1),
        ("hello", 6, 1),
        ("日本語", 7, 1),
        ("连接", 20, 1),
    ]
    vocab = {}
    ttypes = {}
    for text, tid, tt in entries:
        if tt == 3:
            vocab[text] = tid
        else:
            raw = text.encode("utf-8")
            vocab["".join(bt._B2U[b] for b in raw)] = tid
        ttypes[tid] = tt
    return bt.BpeTokenizer(vocab, merges=[], token_types=ttypes)


class TestControlVectorConfigAndArgs(unittest.TestCase):
    def test_default_off_and_args_passthrough(self):
        cfg = cv.ControlVectorConfig.from_dict(None)
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.path, "")
        self.assertEqual(cfg.mode, "project")
        self.assertEqual(cfg.dir, "per-layer")
        self.assertEqual(cfg.layers, (4, 44))
        self.assertEqual(cfg.default_scale, 1.0)

        base = ["--pack", "p"]
        out = cv.control_vector_args({"args": base}, base, env={})
        self.assertEqual(out, base)

    def test_args_expansion_and_kill_switch(self):
        cfg = {
            "cwd": "C:/work",
            "control_vector": {
                "enabled": False,
                "path": "data/cvec/synth.gguf",
                "mode": "project",
                "dir": "per-layer",
                "layers": [4, 44],
                "default_scale": 0.8,
            },
        }
        out = cv.control_vector_args(cfg, ["--pack", "p"], env={})
        self.assertIn("--control-vector-scaled", out)
        idx = out.index("--control-vector-scaled")
        self.assertTrue(out[idx + 1].endswith("synth.gguf:1.0"))
        self.assertIn("--control-vector-layer-range", out)
        r_idx = out.index("--control-vector-layer-range")
        self.assertEqual(out[r_idx + 1 : r_idx + 3], ["4", "44"])
        self.assertIn("--cvec-mode", out)
        self.assertIn("--cvec-dir", out)

        # Kill-Switch blocks flag expansion completely
        out_ks1 = cv.control_vector_args(cfg, ["--pack", "p"], env={"STRATA_CVEC_ENABLE": "0"})
        self.assertEqual(out_ks1, ["--pack", "p"])
        out_ks2 = cv.control_vector_args(cfg, ["--pack", "p"], env={"ARCHI_CVEC_ENABLE": "off"})
        self.assertEqual(out_ks2, ["--pack", "p"])

    def test_kill_switch_precedence(self):
        from own.serve import lang_guard as lg
        for fn in (cv.is_kill_switched, lg.is_cvec_kill_switched):
            self.assertTrue(fn({"ARCHI_CVEC_ENABLE": "0"}))
            self.assertTrue(fn({"STRATA_CVEC_ENABLE": "0"}))                       # hidden fallback
            self.assertFalse(fn({"ARCHI_CVEC_ENABLE": "1", "STRATA_CVEC_ENABLE": "0"}))   # ARCHI_* wins
            self.assertTrue(fn({"ARCHI_CVEC_ENABLE": "off", "STRATA_CVEC_ENABLE": "1"}))
            self.assertFalse(fn({}))

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            cv.ControlVectorConfig.from_dict({"mode": "invalid"})
        with self.assertRaises(ValueError):
            cv.ControlVectorConfig.from_dict({"dir": "bad"})
        with self.assertRaises(ValueError):
            cv.ControlVectorConfig.from_dict({"layers": [44, 4]})
        with self.assertRaises(ValueError):
            cv.ControlVectorConfig.from_dict({"default_scale": float("nan")})


class TestControlVectorThreeLayerPriority(unittest.TestCase):
    def test_unloaded_ignores_safely_no_400(self):
        mgr = cv.ControlVectorManager(None)
        buf = io.StringIO()
        with redirect_stderr(buf):
            plan = mgr.resolve_request({"experimental_speed_projection": True, "cvec_scale": 0.9}, {"cvec_loaded": 0}, env={})
        self.assertIsNone(plan)
        self.assertIn("ignored safely", buf.getvalue())
        m = mgr.metrics({"cvec_loaded": 0}, env={})
        self.assertFalse(m["loaded"])
        self.assertFalse(m["enabled"])
        self.assertEqual(m["requests_steered"], 0)
        self.assertEqual(m["requests_ignored_unloaded"], 1)

    def test_loaded_default_off_and_per_request_override(self):
        cfg = cv.ControlVectorConfig.from_dict({
            "enabled": False,
            "path": "synth.gguf",
            "mode": "project",
            "layers": [4, 44],
            "default_scale": 1.0,
        })
        mgr = cv.ControlVectorManager(cfg)
        info = {"cvec_loaded": 1, "cvec": "project:4-44"}

        # Default request: OFF
        p0 = mgr.resolve_request({}, info, env={})
        self.assertEqual(p0, {"cvec": 0, "cvec_scale": 0.0})

        # Keepwarm: always OFF and not counted
        pk = mgr.resolve_request({"experimental_speed_projection": True}, info, internal_keepwarm=True, env={})
        self.assertEqual(pk, {"cvec": 0, "cvec_scale": 0.0})

        # API opt-in: experimental_speed_projection=True -> default_scale=1.0
        p1 = mgr.resolve_request({"experimental_speed_projection": True}, info, env={})
        self.assertEqual(p1, {"cvec": 1, "cvec_scale": 1.0})

        # API continuous scale via extra_body
        p2 = mgr.resolve_request({"extra_body": {"cvec_scale": 0.5}}, info, env={})
        self.assertEqual(p2, {"cvec": 1, "cvec_scale": 0.5})

        # API explicit False beats cvec_scale
        p3 = mgr.resolve_request({"experimental_speed_projection": False, "cvec_scale": 0.8}, info, env={})
        self.assertEqual(p3, {"cvec": 0, "cvec_scale": 0.0})

        # Layer-1 Kill-Switch beats API opt-in
        buf = io.StringIO()
        with redirect_stderr(buf):
            p_ks = mgr.resolve_request({"experimental_speed_projection": True}, info, env={"STRATA_CVEC_ENABLE": "0"})
        self.assertIsNone(p_ks)

        m = mgr.metrics(info, env={})
        self.assertTrue(m["loaded"])
        self.assertFalse(m["enabled"])
        self.assertEqual(m["layers"], [4, 44])
        self.assertEqual(m["mode"], "project")
        self.assertEqual(m["requests_steered"], 2)
        self.assertEqual(m["requests_overridden"], 3)

        m_ks = mgr.metrics(info, env={"STRATA_CVEC_ENABLE": "0"})
        self.assertTrue(m_ks["kill_switch"])
        self.assertFalse(m_ks["loaded"])
        self.assertFalse(m_ks["enabled"])

    def test_loaded_default_on_and_api_off(self):
        cfg = cv.ControlVectorConfig.from_dict({
            "enabled": True,
            "path": "synth.gguf",
            "default_scale": 0.75,
        })
        mgr = cv.ControlVectorManager(cfg)
        info = {"cvec_loaded": 1, "cvec": "project:4-44"}

        p_def = mgr.resolve_request({}, info, env={})
        self.assertEqual(p_def, {"cvec": 1, "cvec_scale": 0.75})

        p_off = mgr.resolve_request({"experimental_speed_projection": False}, info, env={})
        self.assertEqual(p_off, {"cvec": 0, "cvec_scale": 0.0})

        p_zero = mgr.resolve_request({"cvec_scale": 0.0}, info, env={})
        self.assertEqual(p_zero, {"cvec": 0, "cvec_scale": 0.0})

    def test_invalid_cvec_scale_raises_value_error(self):
        mgr = cv.ControlVectorManager({"enabled": False, "path": "x.gguf"})
        with self.assertRaises(ValueError):
            mgr.resolve_request({"cvec_scale": "not_a_number"}, {"cvec_loaded": 1}, env={})
        with self.assertRaises(ValueError):
            mgr.resolve_request({"cvec_scale": float("inf")}, {"cvec_loaded": 1}, env={})


class TestIpcAndServerCoexistence(unittest.TestCase):
    def test_sampling_keys_byte_identical_when_unloaded_and_emits_cvec_when_set(self):
        self.assertEqual(ipc.sampling_keys({"temperature": 0.6}), " temperature=0.6")
        s = {"temperature": 0.6, "cvec": 1, "cvec_scale": 0.5}
        ks = ipc.sampling_keys(s)
        self.assertIn("cvec=1", ks)
        self.assertIn("cvec_scale=0.5", ks)

        s0 = {"cvec": 0, "cvec_scale": 0.0}
        ks0 = ipc.sampling_keys(s0)
        self.assertEqual(ks0, " cvec=0 cvec_scale=0")

    def test_service_r2_and_r3_coexistence(self):
        tok = _tiny_tokenizer()
        eng = srv.MockEngine(tok)
        eng.info["cvec_loaded"] = 1
        eng.info["cvec"] = "project:4-44"
        tmpl = srv.cc.ChatTemplateWrapper(None)
        cvec_cfg = cv.ControlVectorConfig.from_dict({"enabled": False, "path": "synth.gguf", "layers": [4, 44]})
        svc = srv.Service(eng, tok, tmpl, model_name="test", vision=srv.MockVision(), cvec_cfg=cvec_cfg)
        try:
            # 1) Default request: both R3 and R2 OFF
            list(svc.events({"messages": [{"role": "user", "content": "hello"}]}, threading.Event()))
            self.assertNotIn("bias_groups", eng.last_sampling)
            self.assertEqual(eng.last_sampling.get("cvec"), 0)
            self.assertEqual(eng.last_sampling.get("cvec_scale"), 0.0)

            # 2) Simultaneous R3 Language Guard + R2 Control Vector request
            list(svc.events(
                {
                    "messages": [{"role": "user", "content": "日本語で説明して"}],
                    "lang_guard": "ja",
                    "experimental_speed_projection": True,
                    "cvec_scale": 0.6,
                },
                threading.Event(),
            ))
            self.assertIn("ja_zh", eng.last_sampling.get("bias_groups", ""))
            self.assertEqual(eng.last_sampling.get("cvec"), 1)
            self.assertAlmostEqual(eng.last_sampling.get("cvec_scale"), 0.6, places=6)

            m = svc.metrics()["runtime_control"]
            self.assertEqual(m["lang_guard"]["requests_guarded"], 1)
            self.assertTrue(m["control_vector"]["loaded"])
            self.assertEqual(m["control_vector"]["requests_steered"], 1)
            self.assertEqual(m["control_vector"]["layers"], [4, 44])
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
