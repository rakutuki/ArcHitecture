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



def _write_synth_cvec_gguf(path: Path, arch: str, tensors: list[tuple[str, list[int]]]):
    import struct as _st
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(_st.pack("<IQQ", 3, len(tensors), 1 if arch else 0))
        if arch:
            kb = b"general.architecture"
            vb = arch.encode("utf-8")
            f.write(_st.pack("<Q", len(kb)) + kb + _st.pack("<IQ", 8, len(vb)) + vb)
        off = 0
        for name, dims in tensors:
            nb = name.encode("utf-8")
            f.write(_st.pack("<Q", len(nb)) + nb + _st.pack("<I", len(dims)))
            for d in dims:
                f.write(_st.pack("<Q", d))
            f.write(_st.pack("<IQ", 0, off))
            off += 32


class TestWave66PresetAutoDiscovery(unittest.TestCase):
    def test_header_inspector_and_5_profile_coexistence(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cvecs = root / "models" / "control_vectors"
            cvecs.mkdir(parents=True, exist_ok=True)

            bad_corrupt = cvecs / "00_corrupt.gguf"
            bad_corrupt.write_bytes(b"NOT_GGUF_BYTES")
            bad_2d = root / "bad_2d.gguf"
            _write_synth_cvec_gguf(bad_2d, "controlvector", [("direction.4", [2, 1024])])
            bad_arch = root / "bad_arch.gguf"
            _write_synth_cvec_gguf(bad_arch, "qwen3", [("direction.4", [2048])])

            self.assertFalse(cv.inspect_cvec_gguf_header(bad_corrupt)["ok"])
            self.assertFalse(cv.inspect_cvec_gguf_header(bad_2d)["ok"])
            self.assertFalse(cv.inspect_cvec_gguf_header(bad_arch)["ok"])

            cv2560 = cvecs / "a_cvec_2560.gguf"
            _write_synth_cvec_gguf(cv2560, "controlvector", [("direction.4", [2560]), ("direction.44", [2560])])
            r2560 = cv.inspect_cvec_gguf_header(cv2560)
            self.assertTrue(r2560["ok"] and r2560["dim"] == 2560 and r2560["min_layer"] == 4 and r2560["max_layer"] == 44)

            # With only 2560d present, Qwen4 (2048d) preset=auto + enabled=True must fail closed
            q4_pack = root / "data" / "packs" / "qwen4_35b_a3b_ud_iq4_xs"
            q4_pack.mkdir(parents=True, exist_ok=True)
            q4_cfg = {
                "cwd": str(root),
                "exe": "build/architec-q4.exe",
                "model_name": "architec-qwen4-35b-a3b-small",
                "args": ["--pack", "data/packs/qwen4_35b_a3b_ud_iq4_xs"],
                "control_vector": {"enabled": False, "preset": "auto", "path": ""},
            }
            # Default OFF -> 0 flags emitted
            self.assertEqual(cv.control_vector_args(q4_cfg, list(q4_cfg["args"]), env={}), q4_cfg["args"])
            with self.assertRaises(ValueError):
                cv.control_vector_args(q4_cfg, list(q4_cfg["args"]), env={}, cli_overrides={"enabled": "on"})

            # Add z_cvec_2048.gguf side-by-side (alphabetically AFTER a_cvec_2560.gguf)
            cv2048 = cvecs / "z_cvec_2048.gguf"
            _write_synth_cvec_gguf(cv2048, "controlvector", [("direction.4", [2048]), ("direction.36", [2048])])

            profiles = [
                ("ud_iq4_xs", "build/architec.exe", "architec-ud-iq4-xs", [], "a_cvec_2560.gguf", ["4", "44"]),
                ("gsq_rco_iq3_s", "build/architec.exe", "architec-iq3-s", [], "a_cvec_2560.gguf", ["4", "44"]),
                ("gyro_m_tq2_0", "build/architec.exe", "architec-gyro-m", [], "a_cvec_2560.gguf", ["4", "44"]),
                ("qwen4_35b_a3b_ud_q4_k_xl", "build/architec-q4.exe", "architec-qwen4-35b-a3b", [], "z_cvec_2048.gguf", ["4", "36"]),
                ("qwen4_35b_a3b_ud_q4_k_xl", "build/architec-q4.exe", "architec-qwen4-35b-a3b",
                 ["--loop-adapter", "data/models/qwen4_35b_a3b_ud_q4_k_xl/loop_sidecar.safetensors", "--loop-mode", "auto"],
                 "z_cvec_2048.gguf", ["4", "36"]),
                ("qwen4_35b_a3b_ud_iq4_xs", "build/architec-q4.exe", "architec-qwen4-35b-a3b-small", [], "z_cvec_2048.gguf", ["4", "36"]),
            ]
            for pack_sub, exe, mname, extra_args, exp_fname, exp_layers in profiles:
                pdir = root / "data" / "packs" / pack_sub
                pdir.mkdir(parents=True, exist_ok=True)
                base_args = ["--pack", f"data/packs/{pack_sub}"] + extra_args
                pcfg = {
                    "cwd": str(root),
                    "exe": exe,
                    "model_name": mname,
                    "args": base_args,
                    "control_vector": {"enabled": False, "preset": "auto", "path": ""},
                }
                # OFF -> untouched
                self.assertEqual(cv.control_vector_args(pcfg, base_args, env={}), base_args)
                # ON via CLI --cvec-enabled on --cvec-preset auto -> auto-discovers matching GGUF & layers
                rcfg = cv.resolve_cvec_config(
                    pcfg, base_args, env={}, cli_overrides={"enabled": "on", "preset": "auto"}
                )
                self.assertTrue(rcfg.enabled)
                self.assertTrue(rcfg.path.endswith(exp_fname), f"{mname} resolved {rcfg.path}")
                out_args = cv.control_vector_args(pcfg, base_args, env={}, resolved_cvec=rcfg)
                s_idx = out_args.index("--control-vector-scaled")
                self.assertTrue(out_args[s_idx + 1].endswith(f"{exp_fname}:1.0"))
                l_idx = out_args.index("--control-vector-layer-range")
                self.assertEqual(out_args[l_idx + 1 : l_idx + 3], exp_layers)

                # Kill-Switch overrides preset=auto cleanly
                self.assertEqual(
                    cv.control_vector_args(
                        pcfg, base_args, env={"ARCHI_CVEC_ENABLE": "0"}, cli_overrides={"enabled": "on", "preset": "auto"}
                    ),
                    base_args,
                )

            # Abliterated & unknown packs reject preset=auto
            abl_cfg = {
                "cwd": str(root),
                "exe": "build/architec.exe",
                "model_name": "architec-iq3-s",
                "args": ["--pack", "data/packs/iq3_s_abl"],
                "control_vector": {"enabled": True, "preset": "auto", "path": ""},
            }
            with self.assertRaises(ValueError):
                cv.resolve_cvec_config(abl_cfg, abl_cfg["args"], env={})


def _write_selfcalib_cvec_gguf(
    path: Path,
    dim: int,
    layers: list[int],
    *,
    recommended_scale: float | None = None,
    preset: str = "over_refusal",
    layer_start: int | None = None,
    layer_end: int | None = None,
):
    import struct as _st
    kv = [
        ("general.architecture", 8, b"controlvector"),
        ("controlvector.method", 8, b"self-calibrated-svd-v1"),
        ("controlvector.preset", 8, preset.encode("utf-8")),
    ]
    if layer_start is not None:
        kv.append(("controlvector.layer_start", 4, _st.pack("<I", layer_start)))
    if layer_end is not None:
        kv.append(("controlvector.layer_end", 4, _st.pack("<I", layer_end)))
    if recommended_scale is not None:
        kv.append(("controlvector.recommended_scale", 6, _st.pack("<f", float(recommended_scale))))

    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(_st.pack("<IQQ", 3, len(layers), len(kv)))
        for k, vt, payload in kv:
            kb = k.encode("utf-8")
            f.write(_st.pack("<Q", len(kb)) + kb + _st.pack("<I", vt))
            if vt == 8:
                f.write(_st.pack("<Q", len(payload)) + payload)
            else:
                f.write(payload)
        off = 0
        for l in layers:
            nb = f"direction.{l}".encode("utf-8")
            f.write(_st.pack("<Q", len(nb)) + nb + _st.pack("<IQ", 1, dim) + _st.pack("<IQ", 0, off))
            off += 32


class TestWave9SelfCalibMetadataAutoSync(unittest.TestCase):
    def test_recommended_scale_and_layers_auto_sync_vs_teacher_backward_compat(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cvecs = root / "models" / "control_vectors"
            cvecs.mkdir(parents=True, exist_ok=True)
            q4_pack = root / "data" / "packs" / "qwen4_35b_a3b_ud_iq4_xs"
            q4_pack.mkdir(parents=True, exist_ok=True)
            q38_pack = root / "data" / "packs" / "ud_iq4_xs"
            q38_pack.mkdir(parents=True, exist_ok=True)

            # 1) Self-calibrated 2048d composite GGUF (scale=0.50, layers 12..36)
            sc2048 = cvecs / "qwen4-2048d-selfcalib-composite.gguf"
            _write_selfcalib_cvec_gguf(
                sc2048, 2048, list(range(12, 37)),
                recommended_scale=0.50, preset="composite", layer_start=12, layer_end=36,
            )
            insp = cv.inspect_cvec_gguf_header(sc2048)
            self.assertTrue(insp["ok"])
            self.assertAlmostEqual(insp["recommended_scale"], 0.50, places=5)
            self.assertEqual(insp["layer_start"], 12)
            self.assertEqual(insp["layer_end"], 36)
            self.assertEqual(insp["preset"], "composite")
            self.assertEqual(insp["method"], "self-calibrated-svd-v1")

            # Auto-discovery adopts recommended_scale=0.50 and layers=(12, 36)
            q4_cfg = {
                "cwd": str(root),
                "exe": "build/architec-q4.exe",
                "model_name": "architec-qwen4-35b-a3b-small",
                "args": ["--pack", "data/packs/qwen4_35b_a3b_ud_iq4_xs"],
                "control_vector": {"enabled": True, "preset": "auto", "path": ""},
            }
            rcfg = cv.resolve_cvec_config(q4_cfg, q4_cfg["args"], env={})
            self.assertAlmostEqual(rcfg.default_scale, 0.50, places=5)
            self.assertEqual(rcfg.layers, (12, 36))
            args_out = cv.control_vector_args(q4_cfg, q4_cfg["args"], env={}, resolved_cvec=rcfg)
            li = args_out.index("--control-vector-layer-range")
            self.assertEqual(args_out[li + 1 : li + 3], ["12", "36"])

            # Explicit CLI override wins over GGUF metadata
            rcfg_cli = cv.resolve_cvec_config(
                q4_cfg, q4_cfg["args"], env={},
                cli_overrides={"default_scale": 0.90, "layers": "8,30"},
            )
            self.assertAlmostEqual(rcfg_cli.default_scale, 0.90, places=5)
            self.assertEqual(rcfg_cli.layers, (8, 30))

            # Explicit path without default_scale/layers adopts GGUF metadata
            for preset_name, exp_scale, lo, hi in [
                ("over_refusal", 0.75, 11, 44),
                ("ja_natural", 0.45, 7, 35),
                ("composite", 0.50, 10, 36),
            ]:
                p = root / f"test_{preset_name}.gguf"
                _write_selfcalib_cvec_gguf(
                    p, 2560, list(range(lo, hi + 1)),
                    recommended_scale=exp_scale, preset=preset_name, layer_start=lo, layer_end=hi,
                )
                cfg_p = {
                    "cwd": str(root),
                    "exe": "build/architec.exe",
                    "args": ["--pack", "data/packs/ud_iq4_xs"],
                    "control_vector": {"enabled": True, "path": str(p)},
                }
                r_p = cv.resolve_cvec_config(cfg_p, cfg_p["args"], env={})
                self.assertAlmostEqual(r_p.default_scale, exp_scale, places=5)
                self.assertEqual(r_p.layers, (lo, hi))

                # Explicit JSON default_scale and layers win
                cfg_exp = {
                    "cwd": str(root),
                    "exe": "build/architec.exe",
                    "args": ["--pack", "data/packs/ud_iq4_xs"],
                    "control_vector": {"enabled": True, "path": str(p), "default_scale": 0.85, "layers": [6, 40]},
                }
                r_exp = cv.resolve_cvec_config(cfg_exp, cfg_exp["args"], env={})
                self.assertAlmostEqual(r_exp.default_scale, 0.85, places=5)
                self.assertEqual(r_exp.layers, (6, 40))

            # 2) Legacy teacher 2560d GGUF (no recommended_scale metadata) preserves scale=1.0 & [4, 44]
            teacher2560 = cvecs / "teacher-2560d.gguf"
            _write_synth_cvec_gguf(teacher2560, "controlvector", [("direction.1", [2560]), ("direction.47", [2560])])
            t_insp = cv.inspect_cvec_gguf_header(teacher2560)
            self.assertTrue(t_insp["ok"] and t_insp["recommended_scale"] is None)
            q38_cfg = {
                "cwd": str(root),
                "exe": "build/architec.exe",
                "model_name": "architec-ud-iq4-xs",
                "args": ["--pack", "data/packs/ud_iq4_xs"],
                "control_vector": {"enabled": True, "preset": "auto", "path": ""},
            }
            r_t = cv.resolve_cvec_config(q38_cfg, q38_cfg["args"], env={})
            self.assertAlmostEqual(r_t.default_scale, 1.0, places=6)
            self.assertEqual(r_t.layers, (4, 44))


def _write_rank2_cvec_gguf(
    path: Path,
    dim: int,
    layers: list[int],
    *,
    dir2_layers: list[int] | None = None,
    dir2_dim: int | None = None,
    dir2_dims: int = 1,
    dir2_names: list[str] | None = None,
    meta: bool = True,
    recommended_scale: float = 1.25,
    recommended_scale2: float | None = 1.0625,
    scale2_ratio: float | None = 0.85,
):
    import struct as _st
    kv = [("general.architecture", 8, b"controlvector")]
    if meta:
        kv.append(("controlvector.rank", 4, _st.pack("<I", 2)))
        kv.append(("controlvector.recommended_scale", 6, _st.pack("<f", recommended_scale)))
        if recommended_scale2 is not None:
            kv.append(("controlvector.recommended_scale2", 6, _st.pack("<f", recommended_scale2)))
        if scale2_ratio is not None:
            kv.append(("controlvector.scale2_ratio", 6, _st.pack("<f", scale2_ratio)))
        kv.append(("controlvector.basis_type", 8, b"dual_mode_gs"))
        kv.append(("controlvector.layer_start", 4, _st.pack("<I", layers[0])))
        kv.append(("controlvector.layer_end", 4, _st.pack("<I", layers[-1])))
    names = [(f"direction.{l}", [dim]) for l in layers]
    if dir2_names is not None:
        names += [(n, [dir2_dim or dim]) for n in dir2_names]
    else:
        names += [(f"direction2.{l}", [dir2_dim or dim] * dir2_dims) for l in (dir2_layers if dir2_layers is not None else layers)]
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(_st.pack("<IQQ", 3, len(names), len(kv)))
        for k, vt, payload in kv:
            kb = k.encode("utf-8")
            f.write(_st.pack("<Q", len(kb)) + kb + _st.pack("<I", vt))
            f.write((_st.pack("<Q", len(payload)) + payload) if vt == 8 else payload)
        off = 0
        for name, dims in names:
            nb = name.encode("utf-8")
            f.write(_st.pack("<Q", len(nb)) + nb + _st.pack("<I", len(dims)))
            for d in dims:
                f.write(_st.pack("<Q", d))
            f.write(_st.pack("<IQ", 0, off))
            off += 32


R2_INFO = {"cvec_loaded": 1, "cvec": "project:8-33:r2"}


def _rank2_manager(td: Path, **cvec_extra):
    p = td / "r2.gguf"
    _write_rank2_cvec_gguf(p, 64, list(range(8, 34)))
    raw = {"enabled": True, "path": str(p)}
    raw.update(cvec_extra)
    cfg = {"cwd": str(td), "exe": "build/architec.exe", "args": [], "control_vector": raw}
    rcfg = cv.resolve_cvec_config(cfg, cfg["args"], env={})
    return cfg, rcfg, cv.ControlVectorManager(rcfg, engine_env={"ARCHI_CVEC_ENABLE": "1"})


class TestRank2HeaderAndInfo(unittest.TestCase):
    def test_rank2_header_read_and_rank1_backward_compat(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "r2.gguf"
            _write_rank2_cvec_gguf(p, 64, list(range(8, 34)))
            insp = cv.inspect_cvec_gguf_header(p)
            self.assertTrue(insp["ok"], insp["error"])
            self.assertEqual((insp["rank"], insp["meta_rank"], insp["n_directions"], insp["n_directions2"]), (2, 2, 26, 26))
            self.assertAlmostEqual(insp["recommended_scale"], 1.25, places=5)
            self.assertAlmostEqual(insp["recommended_scale2"], 1.0625, places=5)
            self.assertAlmostEqual(insp["scale2_ratio"], 0.85, places=5)
            self.assertEqual(insp["basis_type"], "dual_mode_gs")
            self.assertEqual((insp["min_layer"], insp["max_layer"], insp["dim"]), (8, 33, 64))

            # ratio is derived from recommended_scale2 / recommended_scale when absent
            p2 = root / "r2b.gguf"
            _write_rank2_cvec_gguf(p2, 64, [8, 9], scale2_ratio=None)
            self.assertAlmostEqual(cv.inspect_cvec_gguf_header(p2)["scale2_ratio"], 0.85, places=5)

            # Rank-1 GGUF stays untouched
            p1 = root / "r1.gguf"
            _write_synth_cvec_gguf(p1, "controlvector", [("direction.8", [64]), ("direction.9", [64])])
            r1 = cv.inspect_cvec_gguf_header(p1)
            self.assertTrue(r1["ok"])
            self.assertEqual((r1["rank"], r1["meta_rank"], r1["n_directions2"]), (1, 1, 0))
            self.assertIsNone(r1["recommended_scale2"])
            self.assertIsNone(r1["scale2_ratio"])
            self.assertEqual(r1["basis_type"], "")

    def test_direction2_strict_validation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cases = {
                "dim_mismatch": dict(dir2_layers=[8], dir2_dim=32),
                "not_1d": dict(dir2_layers=[8], dir2_dims=2),
                "bad_suffix": dict(dir2_names=["direction2.x8"]),
                "non_ascii_suffix": dict(dir2_names=["direction2.٨"]),
                "range": dict(dir2_names=["direction2.10001"]),
                "empty_suffix": dict(dir2_names=["direction2."]),
            }
            for name, kw in cases.items():
                p = root / f"{name}.gguf"
                _write_rank2_cvec_gguf(p, 64, [8, 9], **kw)
                insp = cv.inspect_cvec_gguf_header(p)
                self.assertFalse(insp["ok"], name)
                self.assertTrue(insp["error"], name)

    def test_info_summary_rank_parse(self):
        for s, mode, layers, rank in [
            ("project:8-33:r2", "project", [8, 33], 2),
            ("project:8-33:single12:r2", "project", [8, 33], 2),
            ("project:4-44", "project", [4, 44], 1),
            ("add:8-33:r2", "add", [8, 33], 2),
        ]:
            self.assertEqual(cv._parse_info_summary(s), (mode, layers))
            self.assertEqual(cv._parse_info_rank(s), rank)
            self.assertEqual(cv._parse_info_summary_full(s), (mode, layers, rank))
        self.assertEqual(cv._parse_info_rank(None), 1)
        self.assertEqual(cv._parse_info_rank("0"), 1)


class TestRank2ConfigAndNoDoubleScaling(unittest.TestCase):
    def test_selfcalib_autosync_and_args(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            cfg, rcfg, _mgr = _rank2_manager(Path(td))
            self.assertAlmostEqual(rcfg.default_scale, 1.25, places=5)
            self.assertAlmostEqual(rcfg.scale2_ratio, 0.85, places=5)
            self.assertAlmostEqual(rcfg.device_base_scale2, 0.85, places=5)
            self.assertAlmostEqual(rcfg.recommended_scale2, 1.0625, places=5)
            self.assertEqual((rcfg.rank, rcfg.layers, rcfg.basis_type), (2, (8, 33), "dual_mode_gs"))
            out = cv.control_vector_args(cfg, [], env={}, resolved_cvec=rcfg)
            self.assertIn("--control-vector-scaled", out)
            self.assertTrue(out[out.index("--control-vector-scaled") + 1].endswith(":1.0"))
            self.assertNotIn("--cvec-scale2", out)

    def test_add_mode_explicit_scale2_passes_unit_base(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            cfg, rcfg, _ = _rank2_manager(Path(td), mode="add", default_scale2=0.5)
            self.assertTrue(rcfg.explicit_scale2)
            self.assertEqual(rcfg.device_base_scale2, 1.0)
            out = cv.control_vector_args(cfg, [], env={}, resolved_cvec=rcfg)
            self.assertEqual(out[out.index("--cvec-scale2") + 1], "1.0")
            cfg2, rcfg2, _ = _rank2_manager(Path(td), mode="add")
            self.assertEqual(rcfg2.device_base_scale2, 0.0)
            self.assertNotIn("--cvec-scale2", cv.control_vector_args(cfg2, [], env={}, resolved_cvec=rcfg2))

    def test_scale2_from_cli_and_json(self):
        c = cv.ControlVectorConfig.from_dict({"scale2": 0.4}, cli_overrides=None)
        self.assertEqual((c.default_scale2, c.explicit_scale2), (0.4, True))
        c = cv.ControlVectorConfig.from_dict({}, cli_overrides={"default_scale2": 0.7})
        self.assertEqual((c.default_scale2, c.explicit_scale2), (0.7, True))
        c = cv.ControlVectorConfig.from_dict({})
        self.assertEqual((c.default_scale2, c.explicit_scale2, c.rank, c.device_base_scale2), (None, False, 1, 1.0))

    def test_device_multiplier_helper(self):
        self.assertEqual(cv.compute_device_scale2_multiplier(1.0, 0.0), 0.0)
        self.assertAlmostEqual(cv.compute_device_scale2_multiplier(1.0625, 0.85), 1.25, places=9)

    def test_no_double_multiplication(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _cfg, rcfg, mgr = _rank2_manager(Path(td))
            base = rcfg.device_base_scale2
            self.assertAlmostEqual(base, 0.85, places=5)

            def dev(plan):
                s1 = plan["cvec_scale"]
                s2 = base * plan["cvec_scale2"] if "cvec_scale2" in plan else base * s1
                return s1, s2

            # linked: GEN line stays the legacy two-key form
            plan = mgr.resolve_request({"cvec_scale": 1.25}, R2_INFO)
            self.assertEqual(plan, {"cvec": 1, "cvec_scale": 1.25})
            self.assertEqual(ipc.sampling_keys(plan), " cvec=1 cvec_scale=1.25")
            s1, s2 = dev(plan)
            self.assertAlmostEqual(s2, 1.0625, places=6)
            # independent second axis
            plan = mgr.resolve_request({"cvec_scale": 1.25, "cvec_scale2": 0.50}, R2_INFO)
            self.assertEqual(plan["cvec"], 1)
            self.assertAlmostEqual(plan["cvec_scale"], 1.25, places=6)
            self.assertAlmostEqual(plan["cvec_scale2"], 0.50 / 0.85, places=6)
            self.assertAlmostEqual(base * plan["cvec_scale2"], 0.50, places=6)
            self.assertNotAlmostEqual(base * plan["cvec_scale2"], 0.425, places=3)
            # second axis off
            plan = mgr.resolve_request({"cvec_scale": 1.25, "cvec_scale2": 0.0}, R2_INFO)
            self.assertEqual(plan, {"cvec": 1, "cvec_scale": 1.25, "cvec_scale2": 0.0})
            self.assertEqual(dev(plan), (1.25, 0.0))
            # first axis off, second on
            plan = mgr.resolve_request({"cvec_scale": 0.0, "cvec_scale2": 0.85}, R2_INFO)
            self.assertEqual(plan["cvec"], 1)
            self.assertEqual(plan["cvec_scale"], 0.0)
            self.assertAlmostEqual(plan["cvec_scale2"], 1.0, places=6)
            s1, s2 = dev(plan)
            self.assertEqual(s1, 0.0)
            self.assertAlmostEqual(s2, 0.85, places=6)
            # both off / disabled
            off = {"cvec": 0, "cvec_scale": 0.0}
            self.assertEqual(mgr.resolve_request({"cvec_scale": 0.0}, R2_INFO), off)
            self.assertEqual(mgr.resolve_request({"control_vector": {"enabled": False}}, R2_INFO), off)
            self.assertEqual(mgr.resolve_request({"cvec_scale": 0.0, "cvec_scale2": 0.0}, R2_INFO), off)
            # explicit second axis equal to the linked value collapses to the legacy line
            plan = mgr.resolve_request({"cvec_scale": 1.25, "cvec_scale2": 1.0625}, R2_INFO)
            self.assertEqual(plan, {"cvec": 1, "cvec_scale": 1.25})
            # nested form
            plan = mgr.resolve_request({"control_vector": {"scale": 1.25, "scale2": 0.5}}, R2_INFO)
            self.assertAlmostEqual(plan["cvec_scale2"], 0.5 / 0.85, places=6)
            # extra_body form
            plan = mgr.resolve_request({"extra_body": {"cvec_scale": 1.25, "cvec_scale2": 0.5}}, R2_INFO)
            self.assertAlmostEqual(plan["cvec_scale2"], 0.5 / 0.85, places=6)
            # default (no override): startup recommended scale, linked
            self.assertEqual(mgr.resolve_request({}, R2_INFO), {"cvec": 1, "cvec_scale": 1.25})
            # keepwarm and rank-1 engines are untouched
            self.assertEqual(mgr.resolve_request({}, R2_INFO, internal_keepwarm=True), {"cvec": 0, "cvec_scale": 0.0})
            with self.assertRaises(ValueError):
                mgr.resolve_request({"cvec_scale2": float("nan")}, R2_INFO)

    def test_rank1_engine_never_emits_scale2(self):
        mgr = cv.ControlVectorManager(cv.ControlVectorConfig.from_dict({"enabled": True, "path": "x.gguf"}), engine_env={})
        plan = mgr.resolve_request({"cvec_scale": 0.6, "cvec_scale2": 0.2}, {"cvec_loaded": 1, "cvec": "project:4-44"})
        self.assertEqual(plan, {"cvec": 1, "cvec_scale": 0.6})

    def test_priority_kill_switch_request_runtime_startup(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _cfg, _rcfg, mgr = _rank2_manager(Path(td))
            mgr.update_runtime({"scale": 0.75}, R2_INFO)
            self.assertEqual(mgr.resolve_request({}, R2_INFO), {"cvec": 1, "cvec_scale": 0.75})
            self.assertEqual(mgr.resolve_request({"cvec_scale": 0.5}, R2_INFO), {"cvec": 1, "cvec_scale": 0.5})
            self.assertEqual(mgr.resolve_request({"control_vector": {"enabled": False}}, R2_INFO),
                             {"cvec": 0, "cvec_scale": 0.0})
            mgr.update_runtime({"reset": True}, R2_INFO)
            self.assertEqual(mgr.resolve_request({}, R2_INFO), {"cvec": 1, "cvec_scale": 1.25})
            mgr.update_runtime({"scale": 0.75}, R2_INFO)
            with redirect_stderr(io.StringIO()):
                self.assertIsNone(mgr.resolve_request({"cvec_scale": 0.5}, R2_INFO, env={"ARCHI_CVEC_ENABLE": "0"}))
                self.assertIsNone(mgr.resolve_request({}, R2_INFO, env={"ARCHI_CVEC_ENABLE": "0"}))
            self.assertIsNone(mgr.resolve_request({}, R2_INFO, internal_keepwarm=True, env={"ARCHI_CVEC_ENABLE": "0"}))


class TestInternalCvecEndpoint(unittest.TestCase):
    def test_update_runtime_transitions_and_validation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            _cfg, _rcfg, mgr = _rank2_manager(Path(td))
            st = mgr.status(R2_INFO)
            self.assertFalse(st["override_active"])
            self.assertEqual((st["rank"], st["scale2_ratio"]), (2, 0.85))
            self.assertAlmostEqual(st["scale"], 1.25, places=5)
            self.assertAlmostEqual(st["scale2"], 1.0625, places=5)
            self.assertEqual(st["basis_type"], "dual_mode_gs")
            for v in (0.0, 0.75, 1.25, 1.50, 0.0):
                st = mgr.update_runtime({"scale": v}, R2_INFO)
                self.assertTrue(st["override_active"])
                self.assertAlmostEqual(st["scale"], v, places=6)
                self.assertAlmostEqual(st["scale2"], v * 0.85, places=6)
                want = {"cvec": 0, "cvec_scale": 0.0} if v == 0.0 else {"cvec": 1, "cvec_scale": v}
                self.assertEqual(mgr.resolve_request({}, R2_INFO), want)
            # independent second axis, then scale-only returns to linked
            st = mgr.update_runtime({"scale": 1.25, "scale2": 0.5}, R2_INFO)
            self.assertAlmostEqual(st["scale2"], 0.5, places=6)
            plan = mgr.resolve_request({}, R2_INFO)
            self.assertAlmostEqual(0.85 * plan["cvec_scale2"], 0.5, places=6)
            st = mgr.update_runtime({"scale": 1.5}, R2_INFO)
            self.assertIsNone(st["runtime_override"]["scale2"])
            self.assertEqual(mgr.resolve_request({}, R2_INFO), {"cvec": 1, "cvec_scale": 1.5})
            mgr.update_runtime({"scale2": 0.3}, R2_INFO)
            self.assertIsNotNone(mgr.resolve_request({}, R2_INFO).get("cvec_scale2"))
            mgr.update_runtime({"scale2": "auto"}, R2_INFO)
            self.assertNotIn("cvec_scale2", mgr.resolve_request({}, R2_INFO))
            st = mgr.update_runtime({"enabled": False}, R2_INFO)
            self.assertEqual(mgr.resolve_request({}, R2_INFO), {"cvec": 0, "cvec_scale": 0.0})
            self.assertEqual(st["scale"], 0.0)
            st = mgr.update_runtime({"reset": True}, R2_INFO)
            self.assertFalse(st["override_active"])
            self.assertEqual(mgr.resolve_request({}, R2_INFO), {"cvec": 1, "cvec_scale": 1.25})
            for bad in ({}, {"scale": "x"}, {"scale": float("inf")}, {"scale": True}, {"scale2": float("nan")},
                        {"enabled": "maybe"}, [1]):
                with self.assertRaises(ValueError, msg=repr(bad)):
                    mgr.update_runtime(bad, R2_INFO)
            self.assertFalse(mgr.status(R2_INFO)["override_active"])

    def test_http_get_post(self):
        import json as _json
        import tempfile
        import urllib.error
        import urllib.request
        tok = _tiny_tokenizer()
        with tempfile.TemporaryDirectory() as td:
            _cfg, rcfg, _ = _rank2_manager(Path(td))
            eng = srv.MockEngine(tok)
            eng.info.update(R2_INFO)
            svc = srv.Service(eng, tok, srv.cc.ChatTemplateWrapper(None), model_name="test",
                              vision=srv.MockVision(), cvec_cfg=rcfg)
            httpd = srv.OwnServer(("127.0.0.1", 0), svc)
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            base = "http://127.0.0.1:%d/v1/internal/cvec" % httpd.server_address[1]

            def call(body=None, raw=None):
                data = raw if raw is not None else (None if body is None else _json.dumps(body).encode())
                rq = urllib.request.Request(base, data=data, method="GET" if data is None else "POST",
                                            headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(rq, timeout=10) as r:
                        return r.status, _json.loads(r.read())
                except urllib.error.HTTPError as e:
                    return e.code, _json.loads(e.read())
            try:
                code, st = call()
                self.assertEqual(code, 200)
                self.assertEqual(st["rank"], 2)
                code, st = call({"scale": 0.75})
                self.assertEqual((code, st["override_active"]), (200, True))
                list(svc.events({"messages": [{"role": "user", "content": "hello"}]}, threading.Event()))
                self.assertEqual(eng.last_sampling.get("cvec_scale"), 0.75)
                self.assertNotIn("cvec_scale2", eng.last_sampling)
                code, st = call({"scale": 1.25, "scale2": 0.5})
                list(svc.events({"messages": [{"role": "user", "content": "hello"}]}, threading.Event()))
                self.assertAlmostEqual(eng.last_sampling["cvec_scale2"], 0.5 / 0.85, places=6)
                code, st = call({"reset": True})
                self.assertEqual((code, st["override_active"]), (200, False))
                self.assertEqual(call({"scale": "bad"})[0], 400)
                self.assertEqual(call(raw=b"not json")[0], 400)
            finally:
                httpd.shutdown()
                httpd.server_close()
                svc.close()


class TestIpcCvecScale2Keys(unittest.TestCase):
    def test_sampling_keys_scale2(self):
        self.assertEqual(ipc.sampling_keys({"cvec": 1, "cvec_scale": 1.25, "cvec_scale2": 0.5}),
                         " cvec=1 cvec_scale=1.25 cvec_scale2=0.5")
        self.assertEqual(ipc.sampling_keys({"cvec": 1, "cvec_scale": 0.0, "cvec_scale2": 1.0}),
                         " cvec=1 cvec_scale=0 cvec_scale2=1")
        self.assertEqual(ipc.sampling_keys({"cvec": 1, "cvec_scale": 1.25, "cvec_scale2": 0.0}),
                         " cvec=1 cvec_scale=1.25 cvec_scale2=0")
        # unset: byte-identical to the legacy line
        self.assertEqual(ipc.sampling_keys({"cvec": 1, "cvec_scale": 1.25}), " cvec=1 cvec_scale=1.25")
        self.assertEqual(ipc.sampling_keys({"temperature": 0.6}), " temperature=0.6")


class TestDeepSeek41ControlVector5120d(unittest.TestCase):
    def _write_gguf(self, path: Path, dim: int, lo: int = 4, hi: int = 36) -> None:
        import struct
        n_tensors = hi - lo + 1
        out = bytearray()
        out += b"GGUF"
        out += struct.pack("<IQQ", 3, n_tensors, 0)
        off = 0
        for l in range(lo, hi + 1):
            name = f"direction.{l}".encode("utf-8")
            out += struct.pack("<Q", len(name)) + name
            out += struct.pack("<IQIQ", 1, dim, 0, off)
            off += dim * 4
        pad = (32 - (len(out) % 32)) % 32
        out += b"\x00" * pad
        vec = struct.pack(f"<{dim}f", 1.0, *([0.0] * (dim - 1)))
        for _ in range(n_tensors):
            out += vec
        path.write_bytes(bytes(out))

    def test_family_spec_and_inference(self):
        self.assertIn("deepseek41-5120d", cv.CVEC_FAMILIES)
        spec = cv.CVEC_FAMILIES["deepseek41-5120d"]
        self.assertEqual(spec["dim"], 5120)
        self.assertEqual(spec["n_layers"], 40)
        self.assertEqual(spec["layers"], (4, 36))

        cfg = {
            "exe": "bin/architec-ds4.exe",
            "protocol": "deepseek41",
            "args": ["--pack-dir", "C:/models/pack_iq1s_p320"],
        }
        fam, is_abl = cv.infer_cvec_family_from_cfg(cfg)
        self.assertEqual(fam, "deepseek41-5120d")
        self.assertFalse(is_abl)

    def test_5120d_validation_and_default_off_request_toggle(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p5120 = Path(td) / "ds41-5120d.gguf"
            p2560 = Path(td) / "q38-2560d.gguf"
            self._write_gguf(p5120, 5120, 4, 36)
            self._write_gguf(p2560, 2560, 4, 36)

            cfg_ok = {
                "exe": "bin/architec-ds4.exe",
                "protocol": "deepseek41",
                "args": ["--pack-dir", td],
                "control_vector": {"enabled": False, "path": str(p5120), "layers": [4, 36], "default_scale": 0.9},
            }
            resolved = cv.resolve_cvec_config(cfg_ok)
            self.assertFalse(resolved.enabled)  # default strictly OFF
            self.assertEqual(resolved.layers, (4, 36))

            mgr = cv.ControlVectorManager(resolved)
            info = {"cvec_loaded": 1, "cvec": "project:4-36"}
            self.assertEqual(mgr.resolve_request({}, info, env={}), {"cvec": 0, "cvec_scale": 0.0})
            self.assertEqual(
                mgr.resolve_request({"experimental_speed_projection": True, "cvec_scale": 0.75}, info, env={}),
                {"cvec": 1, "cvec_scale": 0.75},
            )

            cfg_bad = dict(cfg_ok)
            cfg_bad["control_vector"] = {"enabled": True, "path": str(p2560), "layers": [4, 36]}
            with self.assertRaises(ValueError):
                cv.resolve_cvec_config(cfg_bad)


if __name__ == "__main__":
    unittest.main()
