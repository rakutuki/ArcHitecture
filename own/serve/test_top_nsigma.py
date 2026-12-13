# Origin: own (ArcHitecture)
# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-License-Identifier: MIT
"""Unit tests for Top-n-sigma sampling wiring in own/serve (Language Guard spec §7)."""
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_ipc as ei
import server as srv


class TestTopNSigmaEngineIPC(unittest.TestCase):
    def test_off_keeps_sampling_keys_byte_identical(self):
        base = ei.sampling_keys({"temperature": 0.7, "top_p": 0.8, "top_k": 20})
        self.assertEqual(base, ei.sampling_keys({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "top_nsigma": None}))
        self.assertEqual(base, ei.sampling_keys({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "top_nsigma": -1.0}))
        self.assertEqual(base, ei.sampling_keys({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "top_nsigma": 0.0}))
        self.assertNotIn("top_nsigma", " ".join(base))

    def test_positive_emits_top_nsigma_key(self):
        keys = ei.sampling_keys({"temperature": 1.0, "top_nsigma": 1.0})
        self.assertIn("top_nsigma=1", keys)
        keys2 = ei.sampling_keys({"temperature": 1.0, "top_nsigma": 1.25})
        self.assertIn("top_nsigma=1.25", keys2)


class TestTopNSigmaResolution(unittest.TestCase):
    def test_parse_validation(self):
        self.assertIsNone(srv.parse_top_nsigma(None))
        self.assertEqual(srv.parse_top_nsigma(1.0), 1.0)
        self.assertEqual(srv.parse_top_nsigma("1.5"), 1.5)
        self.assertEqual(srv.parse_top_nsigma(-1.0), -1.0)
        self.assertEqual(srv.parse_top_nsigma(0), 0.0)
        for bad in (True, False, float("nan"), float("inf"), float("-inf"), "abc", "nan", "inf", [], {}):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                srv.parse_top_nsigma(bad)

    def test_default_priority_cli_config_env(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARCHI_TOP_NSIGMA", None)
            os.environ.pop("ARCH_TOP_NSIGMA", None)
            self.assertEqual(srv.resolve_default_top_nsigma(None, {}), -1.0)

            os.environ["ARCH_TOP_NSIGMA"] = "1.4"
            self.assertAlmostEqual(srv.resolve_default_top_nsigma(None, {}), 1.4)

            os.environ["ARCHI_TOP_NSIGMA"] = "1.2"
            self.assertAlmostEqual(srv.resolve_default_top_nsigma(None, {}), 1.2)

            self.assertAlmostEqual(srv.resolve_default_top_nsigma(None, {"top_nsigma": 1.1}), 1.1)
            self.assertAlmostEqual(srv.resolve_default_top_nsigma(1.0, {"top_nsigma": 1.1}), 1.0)
            # Explicit <= 0 from CLI disables even if config/env set positive
            self.assertEqual(srv.resolve_default_top_nsigma(-1.0, {"top_nsigma": 1.1}), -1.0)

    def test_env_kill_switch_overrides_config(self):
        cfg = {"top_nsigma": 1.2}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARCHI_TOP_NSIGMA", None)
            os.environ.pop("ARCH_TOP_NSIGMA", None)
            self.assertAlmostEqual(srv.resolve_default_top_nsigma(None, cfg), 1.2)
            for kill_key in ("ARCHI_TOP_NSIGMA", "ARCH_TOP_NSIGMA"):
                for kill_val in ("-1", "0", "-1.0"):
                    os.environ.pop("ARCHI_TOP_NSIGMA", None)
                    os.environ.pop("ARCH_TOP_NSIGMA", None)
                    os.environ[kill_key] = kill_val
                    self.assertEqual(srv.resolve_default_top_nsigma(None, cfg), -1.0, (kill_key, kill_val))
                    # an explicit CLI value still wins over the env kill switch
                    self.assertAlmostEqual(srv.resolve_default_top_nsigma(1.0, cfg), 1.0)
            os.environ.pop("ARCH_TOP_NSIGMA", None)
            os.environ["ARCHI_TOP_NSIGMA"] = "1.4"   # positive env does not override config
            self.assertAlmostEqual(srv.resolve_default_top_nsigma(None, cfg), 1.2)
        # env passed through the config "env" block (process env empty)
        self.assertEqual(srv.resolve_default_top_nsigma(None, {"top_nsigma": 1.2, "env": {"ARCHI_TOP_NSIGMA": "-1"}}, env={}), -1.0)
        self.assertEqual(srv.resolve_default_top_nsigma(None, {"top_nsigma": 1.2}, env={"ARCH_TOP_NSIGMA": "0"}), -1.0)

    def test_request_priority_top_level_vs_extra_body_vs_default(self):
        self.assertEqual(srv.resolve_request_top_nsigma({}, -1.0), -1.0)
        self.assertAlmostEqual(srv.resolve_request_top_nsigma({}, 1.0), 1.0)
        self.assertAlmostEqual(srv.resolve_request_top_nsigma({"extra_body": {"top_nsigma": 1.5}}, 1.0), 1.5)
        self.assertAlmostEqual(
            srv.resolve_request_top_nsigma({"top_nsigma": 1.2, "extra_body": {"top_nsigma": 1.5}}, 1.0), 1.2
        )
        # Explicit <= 0 in request disables server default
        self.assertEqual(srv.resolve_request_top_nsigma({"top_nsigma": 0.0}, 1.0), -1.0)
        self.assertEqual(srv.resolve_request_top_nsigma({"extra_body": {"top_nsigma": -1.0}}, 1.0), -1.0)

    def test_request_invalid_raises(self):
        with self.assertRaises(ValueError):
            srv.resolve_request_top_nsigma({"top_nsigma": True}, -1.0)
        with self.assertRaises(ValueError):
            srv.resolve_request_top_nsigma({"extra_body": {"top_nsigma": math.nan}}, -1.0)
        with self.assertRaises(ValueError):
            srv.resolve_request_top_nsigma({"top_nsigma": "not-a-number"}, -1.0)


if __name__ == "__main__":
    unittest.main()
