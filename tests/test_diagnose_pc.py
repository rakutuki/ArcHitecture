# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Unit tests for tools/diagnose_pc.py schema & deterministic recommendation engine."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import diagnose_pc as dp  # noqa: E402


class TestDiagnosePc(unittest.TestCase):
    def test_cli_json_and_schema_validation(self):
        cmd = [sys.executable, str(ROOT / "tools" / "diagnose_pc.py"), "--json", "--validate-schema"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        doc = json.loads(r.stdout)
        self.assertEqual(doc["schema_version"], dp.SCHEMA_VERSION)
        self.assertEqual(dp.validate_diagnosis_schema(doc), [])
        self.assertFalse(doc["recommendation"]["control_vector_enabled"])

    def test_deterministic_five_profile_rules(self):
        # Rule 1: iGPU UMA -> S
        r_s = dp.compute_recommendation(
            {"valid": True, "total_phys_gib": 31.6, "commit_limit_gib": 64.0},
            {"detected": True, "dedicated_vram_gib": 0.5, "is_igpu_uma": True},
            {"dual_nvme_distinct_physical_disks": False, "primary_drive": {}, "mirror_drive": {}, "same_physical_disk_for_mirror": False},
            [],
        )
        self.assertEqual(r_s["profile"], "S")
        self.assertEqual(r_s["max_context"], 65536)

        # Rule 2: 32GB RAM + 32GB dGPU -> L
        r_l = dp.compute_recommendation(
            {"valid": True, "total_phys_gib": 32.0, "commit_limit_gib": 50.0},
            {"detected": True, "dedicated_vram_gib": 32.0, "is_igpu_uma": False},
            {"dual_nvme_distinct_physical_disks": False, "primary_drive": {}, "mirror_drive": {}, "same_physical_disk_for_mirror": False},
            [],
        )
        self.assertEqual(r_l["profile"], "L")
        self.assertEqual(r_l["max_context"], 131072)
        self.assertIn("PAGEFILE_COMMIT_BELOW_64GIB", r_l["warnings"])

        # Rule 3: 64GB RAM + 32GB dGPU + Dual distinct NVMe + DS4 pack -> X
        r_x = dp.compute_recommendation(
            {"valid": True, "total_phys_gib": 61.6, "commit_limit_gib": 112.0},
            {"detected": True, "dedicated_vram_gib": 32.0, "is_igpu_uma": False},
            {"dual_nvme_distinct_physical_disks": True, "primary_drive": {"valid": True, "is_sata_or_slow": False},
             "mirror_drive": {"valid": True, "is_sata_or_slow": False}, "same_physical_disk_for_mirror": False},
            [{"folder": "pack_iq1s_p320", "display_name": "DeepSeek-V4.1", "path": "C:/pack_iq1s_p320"}],
        )
        self.assertEqual(r_x["profile"], "X")
        self.assertEqual(r_x["ds4_speed_mode"], "lossless")
        self.assertEqual(r_x["max_context"], 262144)

        # Rule 4: 64GB RAM + 32GB dGPU + UD-IQ4_XS (no DS4) -> H
        r_h = dp.compute_recommendation(
            {"valid": True, "total_phys_gib": 61.6, "commit_limit_gib": 112.0},
            {"detected": True, "dedicated_vram_gib": 32.0, "is_igpu_uma": False},
            {"dual_nvme_distinct_physical_disks": False, "primary_drive": {}, "mirror_drive": {}, "same_physical_disk_for_mirror": False},
            [{"folder": "ud_iq4_xs", "display_name": "UD-IQ4_XS", "path": "C:/ud_iq4_xs"}],
        )
        self.assertEqual(r_h["profile"], "H")

        # Rule 5: 64GB RAM + 32GB dGPU + only IQ3_S -> N
        r_n = dp.compute_recommendation(
            {"valid": True, "total_phys_gib": 61.6, "commit_limit_gib": 112.0},
            {"detected": True, "dedicated_vram_gib": 32.0, "is_igpu_uma": False},
            {"dual_nvme_distinct_physical_disks": False, "primary_drive": {}, "mirror_drive": {}, "same_physical_disk_for_mirror": False},
            [{"folder": "gsq_rco_iq3_s", "display_name": "IQ3_S", "path": "C:/gsq_rco_iq3_s"}],
        )
        self.assertEqual(r_n["profile"], "N")

        # SATA + same physical disk warnings
        r_warn = dp.compute_recommendation(
            {"valid": True, "total_phys_gib": 64.0, "commit_limit_gib": 112.0},
            {"detected": True, "dedicated_vram_gib": 32.0, "is_igpu_uma": False},
            {"dual_nvme_distinct_physical_disks": False,
             "primary_drive": {"valid": True, "is_sata_or_slow": True},
             "mirror_drive": {"valid": True, "is_sata_or_slow": True},
             "same_physical_disk_for_mirror": True},
            [{"folder": "pack_iq1s_p320", "display_name": "DeepSeek-V4.1", "path": "C:/pack_iq1s_p320"}],
        )
        self.assertIn("PRIMARY_STORAGE_IS_SLOW_BUS", r_warn["warnings"])
        self.assertIn("MIRROR_STORAGE_IS_SLOW_BUS", r_warn["warnings"])
        self.assertIn("MIRROR_ON_SAME_PHYSICAL_SSD", r_warn["warnings"])


if __name__ == "__main__":
    unittest.main()
