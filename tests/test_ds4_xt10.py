# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Unit tests for Phase XT-10B (JA profile calibration script) and XT-10E (DS41 inline thinking budget wiring)."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from own.serve import ds41_codec as ds41
from own.serve import engine_ipc
from own.serve.server import Service
from tools import calibrate_ds4_ja_profile as calib


class _MockTok:
    eos_ids = [1]

    def encode(self, text: str, parse_special: bool = True):
        if text == ds41.THINK_START:
            return [128798]
        if text == ds41.THINK_END:
            return [128799]
        if text == "\n" + ds41.THINK_END + "\n\n":
            return [198, 128799, 271]
        return [10, 11, 12]

    def decode(self, ids):
        return "".join(str(x) for x in ids)


class _MockTmpl:
    raw = ""


class _MockVision:
    enabled = False


class _MockArchitecEngine(engine_ipc.ArchitecEngine):
    def __init__(self):
        self.info = {"model": "architec-x-deepseek41", "max_context": 32768, "engine": "architec-ds4-1.19.0"}
        self.max_context = 32768
        self.known_ctx = 32768
        self.progress = 0
        self.progress_total = 0
        self.last = {"finish": "stop", "decode_ms": 10.0, "prompt_ms": 5.0}
        self.seen_sampling: list[dict] = []

    def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
        self.seen_sampling.append(dict(sampling))
        yield 42


class TestPhaseXt10(unittest.TestCase):
    def test_calibration_prompts_disjoint_and_dry_run(self):
        self.assertEqual(len(calib.CALIBRATION_PROMPTS), 24)
        ids = [pid for pid, _ in calib.CALIBRATION_PROMPTS]
        self.assertEqual(len(set(ids)), 24)
        # Ensure zero overlap with Slot 2 evaluation benchmark topics
        forbidden_snippets = [
            "投機的デコーディング",
            "地方都市における公共交通網",
            "UTF-8",
            "A・B・C・Dの4人がそれぞれ異なるプログラミング言語",
            "電子計算機の黎明期",
            "日本の四季折々の自然と伝統建築",
        ]
        for pid, text in calib.CALIBRATION_PROMPTS:
            for snip in forbidden_snippets:
                self.assertNotIn(snip, text, f"Calibration prompt {pid} overlaps Slot 2 snippet {snip!r}")

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "calibrate_ds4_ja_profile.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["prompt_count"], 24)

    def test_strp_v1_roundtrip_and_rrf_blend(self):
        import tempfile

        nl, ne = 2, 8
        ja_r = [(l, e) for l in range(nl) for e in range(ne)]
        base_r = list(reversed(ja_r))
        blended = calib.blend_strp_rrf(ja_r, base_r, nl, ne, w_ja=0.65, k=4.0)
        self.assertEqual(len(blended), nl * ne)
        self.assertEqual(len(set(blended)), nl * ne)
        # Top JA expert (0, 0) stays #1, and top base expert (1, 7) is pulled into top half instead of last
        self.assertEqual(blended[0], (0, 0))
        self.assertLess(blended.index((1, 7)), 6)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.bin"
            calib.write_strp_v1(p, nl, ne, blended)
            got_nl, got_ne, got_slots, got_r = calib.read_strp_v1(p)
            self.assertEqual((got_nl, got_ne, got_slots), (nl, ne, nl * ne))
            self.assertEqual(got_r, blended)

    def test_engine_ipc_think_close_ids_serialization(self):
        kv = engine_ipc.sampling_keys({
            "max_think_tokens": 256,
            "think_start_id": 128798,
            "think_end_id": 128799,
            "think_close_ids": [198, 128799, 271],
        })
        self.assertIn("max_think_tokens=256", kv)
        self.assertIn("think_start_id=128798", kv)
        self.assertIn("think_end_id=128799", kv)
        self.assertIn("think_close_ids=198,128799,271", kv)

    def test_ds41_thinking_budget_resolution_and_engine_wiring(self):
        eng = _MockArchitecEngine()
        svc = Service(
            eng,
            _MockTok(),
            _MockTmpl(),
            "architec-x-deepseek41",
            _MockVision(),
            protocol="deepseek41",
            max_think_frac=None,
        )
        self.assertTrue(svc.is_ds41)
        # Default (no budget configured) -> None (zero regression)
        self.assertIsNone(svc._ds41_thinking_budget({}, 512, True))
        # Thinking OFF -> always None
        self.assertIsNone(svc._ds41_thinking_budget({"thinking_budget": 128}, 512, False))
        # Explicit request thinking_budget / reasoning_budget_tokens
        self.assertEqual(svc._ds41_thinking_budget({"thinking_budget": 200}, 512, True), 200)
        self.assertEqual(svc._ds41_thinking_budget({"reasoning_budget_tokens": 300}, 512, True), 300)
        self.assertIsNone(svc._ds41_thinking_budget({"thinking_budget": 0}, 512, True))
        # reasoning_effort="low" -> min(384, int(max_new * 0.5))
        self.assertEqual(svc._ds41_thinking_budget({}, 512, True, reasoning_effort="low"), 256)
        self.assertEqual(svc._ds41_thinking_budget({}, 2048, True, reasoning_effort="low"), 384)
        # Per-request max_think_frac
        self.assertEqual(svc._ds41_thinking_budget({"max_think_frac": 0.5}, 512, True), 256)
        # Invalid values raise ValueError
        with self.assertRaises(ValueError):
            svc._ds41_thinking_budget({"thinking_budget": -5}, 512, True)
        with self.assertRaises(ValueError):
            svc._ds41_thinking_budget({"max_think_frac": 1.5}, 512, True)

        # Explicit server-level max_think_frac applies when configured
        svc_frac = Service(
            eng,
            _MockTok(),
            _MockTmpl(),
            "architec-x-deepseek41",
            _MockVision(),
            protocol="deepseek41",
            max_think_frac=0.6,
        )
        self.assertEqual(svc_frac._ds41_thinking_budget({}, 500, True), 300)


if __name__ == "__main__":
    unittest.main()
