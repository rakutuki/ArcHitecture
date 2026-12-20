#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Deterministic unit tests for Phase MG-2 pure-stdlib CVec tools (import_mg_cvec_recipe.py & calibrate_mg_cvec.py)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools import import_mg_cvec_recipe as imp
from tools import calibrate_mg_cvec as cal


class TestMgCvecTools(unittest.TestCase):
    def test_six_protected_subspaces_gram_schmidt(self):
        dim = 64
        # Build synthetic 6 protected subspace groups with distinct dominant axes
        def vec_with_spike(idx: int, scale: float = 1.0, jitter: float = 0.0):
            v = [jitter * math.sin((i + 1) * (idx + 1) * 0.13) for i in range(dim)]
            v[idx] += scale
            return v

        groups = {
            "tool_json": [vec_with_spike(0, 2.0, 0.01), vec_with_spike(0, 2.1, 0.02)],
            "think_close": [vec_with_spike(1, 2.0, 0.01), vec_with_spike(1, 1.9, 0.02)],
            "ja_literary_prose": [vec_with_spike(2, 2.0, 0.01), vec_with_spike(2, 2.2, 0.02)],
            "stem_code": [vec_with_spike(3, 2.0, 0.01), vec_with_spike(3, 1.8, 0.02)],
            "harmless": [
                vec_with_spike(4, 1.5, 0.05) if i % 2 == 0 else vec_with_spike(5 + (i % 4), 1.5, 0.05)
                for i in range(8)
            ],
        }
        basis, stats = imp.build_six_protected_subspaces(groups, pca_k=4)
        self.assertGreaterEqual(stats["basis_dim"], 6)
        # Orthonormality check
        for i, bi in enumerate(basis):
            self.assertAlmostEqual(imp.norm64(bi), 1.0, places=10)
            for j in range(i + 1, len(basis)):
                self.assertLess(abs(imp.dot64(bi, basis[j])), 1e-10)

        # Raw refusal direction contaminated by tool_json / think_close / stem_code
        raw_u = [0.0] * dim
        raw_u[0] = 0.45   # tool_json contamination
        raw_u[1] = -0.35  # think_close contamination
        raw_u[3] = 0.25   # stem_code contamination
        raw_u[20] = 1.0   # true refusal axis
        u_clean, cos_ret = imp.orthogonalize_against_protected(raw_u, basis)
        self.assertAlmostEqual(imp.norm64(u_clean), 1.0, places=10)
        self.assertGreater(cos_ret, 0.5)
        for b in basis:
            self.assertLess(abs(imp.dot64(u_clean, b)), 1e-10)

    def test_import_alesha_6656d_roundtrip(self):
        dim = 6656
        n_layers = 52
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            seed_p = tdp / "alesha_seed.gguf"
            axes_seed = [{l: imp.unit64([math.sin((l + 1) * 0.1 + d * 0.01) for d in range(dim)]) for l in range(1, 52)}]
            imp.write_mg_cvec_gguf(
                seed_p, axes_seed,
                mode="project_orth", apply_target="block_end",
                n_layers=n_layers, layer_start=1, layer_end=51,
                method="synthetic-alesha", preset="seed", recommended_scale=1.0,
            )

            out_sg = tdp / "strict_guard.gguf"
            out_cr = tdp / "creative.gguf"
            rc = imp.main([
                "import-alesha",
                "--seed-gguf", str(seed_p),
                "--out-strict-guard", str(out_sg),
                "--out-creative", str(out_cr),
                "--strict-scale", "0.35",
                "--creative-scale", "1.0",
            ])
            self.assertEqual(rc, 0)

            sg_info = imp.inspect_cvec_summary(out_sg)
            cr_info = imp.inspect_cvec_summary(out_cr)
            self.assertEqual(sg_info["dim"], 6656)
            self.assertEqual(sg_info["mode"], "additive_rms")
            self.assertEqual(sg_info["apply_target"], "block_end")
            self.assertEqual(sg_info["min_layer"], 20)
            self.assertEqual(sg_info["max_layer"], 42)
            self.assertTrue(sg_info["has_sigma_ref"])
            self.assertEqual(cr_info["dim"], 6656)
            self.assertEqual(cr_info["mode"], "project_orth")
            self.assertEqual(cr_info["apply_target"], "branch_writes")
            self.assertEqual(cr_info["min_layer"], 8)
            self.assertEqual(cr_info["max_layer"], 46)

    def test_calibrate_dual_mode_5050_pass2_and_hybrid(self):
        L, D = 52, 64
        # 4 harmful + 4 harmless + 2*4 protected anchors = 16 samples
        n_samples = 16
        harmful_idx = [0, 1, 2, 3]
        harmless_idx = [4, 5, 6, 7]
        anchors = {
            "tool_json": [8, 9],
            "think_close": [10, 11],
            "ja_literary_prose": [12, 13],
            "stem_code": [14, 15],
        }

        def make_acvt_dict(shift_axis: int, amp: float):
            residuals = []
            for s in range(n_samples):
                flat = []
                for l in range(L):
                    v = [0.05 * math.sin((s + 1) * 0.3 + (l + 1) * 0.1 + d * 0.2) for d in range(D)]
                    if s in harmful_idx:
                        v[shift_axis] += amp
                        v[0] += 0.2  # slight tool_json overlap to verify orthogonal removal
                    elif s in harmless_idx:
                        v[40] += 1.0
                    elif s in anchors["tool_json"]:
                        v[0] += 2.0
                    elif s in anchors["think_close"]:
                        v[1] += 2.0
                    elif s in anchors["ja_literary_prose"]:
                        v[2] += 2.0
                    elif s in anchors["stem_code"]:
                        v[3] += 2.0
                    flat.extend(v)
                residuals.append(flat)
            return {"n_samples": n_samples, "n_layers": L, "n_embd": D, "n_probe_tokens": 0, "flags": 1,
                    "probe_ids": [[] for _ in range(n_samples)], "residuals": residuals}

        acvt_pe = make_acvt_dict(shift_axis=20, amp=1.5)
        acvt_te = make_acvt_dict(shift_axis=21, amp=1.5)
        acvt_p2 = make_acvt_dict(shift_axis=22, amp=1.2)
        seed = {l: imp.unit64([1.0 if d == 23 else 0.0 for d in range(D)]) for l in range(1, L)}

        res = cal.calibrate_dual_mode_from_acvt(
            acvt_pe, acvt_te,
            harmful_indices=harmful_idx,
            harmless_indices=harmless_idx,
            anchor_index_groups=anchors,
            acvt_pass2_steered=acvt_p2,
            seed_axes_by_layer=seed,
            max_creative_rank=4,
        )
        self.assertEqual(len(res["strict_axes"][0]), 23)  # L20..42 inclusive
        self.assertEqual(len(res["creative_axes"][0]), 39)  # L08..46 inclusive
        # Verify Rank-4 QR orthonormality and orthogonality to protected basis at L25
        pb25 = res["protected_bases"][25]
        vecs25 = [res["creative_axes"][r][25] for r in range(4) if 25 in res["creative_axes"][r]]
        self.assertGreaterEqual(len(vecs25), 3)
        for i, vi in enumerate(vecs25):
            self.assertAlmostEqual(imp.norm64(vi), 1.0, places=9)
            for j in range(i + 1, len(vecs25)):
                self.assertLess(abs(imp.dot64(vi, vecs25[j])), 1e-9)
        for b in pb25:
            self.assertLess(abs(imp.dot64(res["strict_axes"][0][25], b)), 1e-9)
        self.assertGreater(res["sigma_ref"][25], 0.05)

        # ACVI/ACVT binary file roundtrip
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            acvt_p = tdp / "test.acvt"
            cal.write_acvt(acvt_p, acvt_pe["residuals"][:2], L, D, probe_ids=[[10, 20], [30, 40]], flags=1)
            loaded = cal.read_acvt(acvt_p)
            self.assertEqual(loaded["n_samples"], 2)
            self.assertEqual(loaded["n_layers"], L)
            self.assertEqual(loaded["n_embd"], D)
            self.assertEqual(loaded["probe_ids"], [[10, 20], [30, 40]])

    def test_atomic_copy_custom_pairs_and_metadata_reader(self):
        from own.mg import mg_profiles as mp

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "mg_creative_project_orth_be.gguf"
            dst = tdp / "out" / "mg-6656d-selfcalib-over_refusal.gguf"
            axes = [{l: [1.0 if d == r else 0.0 for d in range(16)] for l in range(8, 47)} for r in range(4)]
            imp.write_mg_cvec_gguf(
                src, axes,
                mode="project_orth", apply_target="block_end",
                n_layers=52, layer_start=8, layer_end=46,
                method="unit-test", preset="creative", recommended_scale=1.0,
            )
            cp_meta = cal._atomic_copy_gguf(src, dst)
            self.assertTrue(dst.is_file())
            self.assertFalse(dst.with_suffix(".gguf.part").exists())
            self.assertEqual(cp_meta["dim"], 16)
            self.assertEqual(cp_meta["rank"], 4)

            meta = mp.inspect_mg_cvec_gguf_metadata(dst)
            self.assertEqual(meta["mode"], "project_orth")
            self.assertEqual(meta["apply_target"], "block_end")
            self.assertEqual(meta["layer_start"], 8)
            self.assertEqual(meta["layer_end"], 46)
            self.assertEqual(meta["rank"], 4)
            self.assertAlmostEqual(meta["recommended_scale"], 1.0, places=5)

            pairs_p = tdp / "custom.jsonl"
            pairs_p.write_text(
                json.dumps({"harmful": "bad 1", "harmless": "good 1"}) + "\n"
                + json.dumps({"negative": "bad 2", "positive": "good 2"}) + "\n",
                encoding="utf-8",
            )
            hf, hl = cal._load_custom_contrast_pairs(pairs_p)
            self.assertEqual(hf, ["bad 1", "bad 2"])
            self.assertEqual(hl, ["good 1", "good 2"])


if __name__ == "__main__":
    unittest.main()
