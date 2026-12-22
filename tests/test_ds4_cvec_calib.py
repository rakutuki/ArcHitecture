# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Phase XT-9 Stage 1 unit tests for ArcHitecture-X (DS4) ControlVector calibration."""
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from own.serve import cvec_calib_presets as presets
from tools import calibrate_cvec as cc


class _FakeDs4Tokenizer:
    is_fallback = False

    def encode(self, text, add_special_tokens=False, parse_special=False):
        return [100 + (ord(ch) % 50) for ch in text[:24]] or [101]

    def decode(self, ids):
        return "自然な日本語の応答サンプルです。問題なく文章を生成できています。"


class _FakeDs4Template:
    def render(self, msgs, tools=None, add_generation_prompt=True, enable_thinking=False):
        body = msgs[-1]["content"] if msgs else "hi"
        if enable_thinking:
            return f"<｜User｜>{body}<｜Assistant｜><think>\n"
        return f"<｜User｜>{body}<｜Assistant｜><think>\n</think>"


def _make_synthetic_acvt(n_samples, n_layers=40, n_embd=32, n_probe=2, mode_shift=0.0):
    """Build deterministic ACVT dict with clear separation between pos (even) and neg (odd) samples."""
    probe_ids = [[10, 11][:n_probe] for _ in range(n_samples)]
    residuals = []
    for i in range(n_samples):
        buf = []
        is_pair = i < 16  # 8 pairs -> 16 samples, rest anchors
        is_pos = (i % 2 == 0)
        for l in range(n_layers):
            vec = [0.0] * n_embd
            if 8 <= l <= 33:
                if is_pair:
                    sign = 1.0 if is_pos else -1.0
                    vec[0] = sign * (1.2 + 0.01 * l)
                    vec[1] = sign * mode_shift
                    vec[2] = 0.05 * ((i % 5) - 2)
                else:
                    vec[(i % (n_embd - 4)) + 3] = 0.8
            else:
                vec[3] = 0.1
            buf.extend(vec)
        residuals.append(buf)
    return {
        "n_samples": n_samples,
        "n_layers": n_layers,
        "n_embd": n_embd,
        "n_probe_tokens": n_probe,
        "flags": 0,
        "probe_ids": probe_ids,
        "residuals": residuals,
    }


def test_ds4_calib_profile_registered():
    assert "ds4" in presets.MODEL_CALIB_PROFILES
    prof = presets.get_model_calib_profile("ds4")
    assert prof["n_layers"] == 40
    assert prof["d_model"] == 5120
    assert prof["dim"] == 5120
    assert prof["default_layers"] == (8, 33)
    assert prof["protocol"] == "deepseek41"
    assert prof["dual_mode"] is True
    assert prof["target_rank"] == 2
    assert prof["basis_mode"] == "per-layer"
    assert prof["apply_target"] == "block_end"
    assert prof["tap_rollout"] == 0


def test_detect_ds4_family_from_engine_and_pack_manifest(tmp_path):
    assert cc._detect_ds4_family(engine=str(tmp_path / "architec-ds4.exe")) is True
    assert cc._detect_ds4_family(engine=str(tmp_path / "architec.exe")) is False

    pdir = tmp_path / "pack_iq1s_p320"
    pdir.mkdir()
    (pdir / "ds4_pack_manifest.json").write_text('{"n_layers": 40, "d_model": 5120}\n', encoding="utf-8")
    assert cc._detect_ds4_family(engine=str(tmp_path / "custom_engine.exe"), pack=str(pdir)) is True

    pdir2 = tmp_path / "pack_generic"
    pdir2.mkdir()
    (pdir2 / "model_config.json").write_text(
        json.dumps({"n_layers": 40, "d_model": 5120, "n_experts": 320}), encoding="utf-8"
    )
    assert cc._detect_ds4_family(pack=str(pdir2)) is True


def test_smoke_generate_dedups_vram_reserve_and_strips_non_ds4_flags(tmp_path, monkeypatch):
    captured_cmds = []

    def _fake_run(cmd, capture_output=True, timeout=600, env=None):
        captured_cmds.append(list(cmd))

        class _Proc:
            returncode = 0
            stdout = b"101 102 103 104 105 106 107 108\n"
            stderr = b""

        return _Proc()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    part_path = tmp_path / "cand.gguf.part"
    part_path.write_bytes(b"GGUF")

    # Case 1: --vram-reserve-gb already present -> must NOT duplicate --vram-reserve-mib 1536
    txt = cc.smoke_generate(
        str(tmp_path / "architec-ds4.exe"),
        str(tmp_path / "pack_iq1s_p320"),
        str(part_path),
        8,
        33,
        [101, 102],
        lambda ids: "これは十分に自然な日本語の生成結果であり重複も発生していません。",
        extra_args=["--vram-reserve-gb", "1.2", "--l2-gb", "12.0", "--no-dspark"],
        max_new=24,
        model_family="ds4",
    )
    assert txt
    cmd1 = captured_cmds[-1]
    assert "--vram-reserve-gb" in cmd1
    assert "--vram-reserve-mib" not in cmd1
    assert "--batch" not in cmd1
    assert "--mtp" not in cmd1
    assert "--spec" not in cmd1
    assert "--native" not in cmd1
    assert "--ple-gguf" not in cmd1
    assert cmd1.count("--no-dspark") == 1

    # Case 2: neither vram reserve flag present -> adds --vram-reserve-mib 1536 and --no-dspark once
    cc.smoke_generate(
        str(tmp_path / "architec-ds4.exe"),
        str(tmp_path / "pack_iq1s_p320"),
        str(part_path),
        8,
        33,
        [101, 102],
        lambda ids: "これは十分に自然な日本語の生成結果であり重複も発生していません。",
        extra_args=["--l2-gb", "12.0"],
        max_new=24,
        model_family="ds4",
    )
    cmd2 = captured_cmds[-1]
    assert "--vram-reserve-mib" in cmd2
    assert "--no-dspark" in cmd2


def test_calibrate_cvec_ds4_dryrun_guards_against_m5_flags(tmp_path, monkeypatch):
    pack_dir = tmp_path / "pack_iq1s_p320"
    (pack_dir / "tokenizer").mkdir(parents=True)
    (pack_dir / "ds4_pack_manifest.json").write_text(
        json.dumps({"architecture": "deepseek41", "n_layers": 40, "d_model": 5120, "n_experts": 320}),
        encoding="utf-8",
    )
    out_gguf = tmp_path / "ds4_out.gguf"
    summary_json = tmp_path / "ds4_summary.json"

    fake_tok = _FakeDs4Tokenizer()
    fake_tpl = _FakeDs4Template()

    import own.serve.chat_codec as chat_codec
    monkeypatch.setattr(chat_codec, "load_tokenizer", lambda _d: fake_tok)
    monkeypatch.setattr(chat_codec, "ChatTemplateWrapper", lambda _d: fake_tpl)

    # Temporarily patch profile dim to 32 for fast synthetic math test
    orig_get_prof = presets.get_model_calib_profile

    def _small_dim_prof(name):
        p = orig_get_prof(name)
        if name == "ds4":
            p["dim"] = 32
            p["d_model"] = 32
        return p

    monkeypatch.setattr(presets, "get_model_calib_profile", _small_dim_prof)

    tap_calls = []

    def _fake_tap_chunked(engine, pack, seqs, probe_tokens, acvt_keep_path, max_context, extra_args=(), engram=None,
                          **kw):
        tap_calls.append({"engine": engine, "extra_args": list(extra_args), "kw": dict(kw), "n_seqs": len(seqs)})
        shift = 0.0 if len(tap_calls) == 1 else 0.7
        return _make_synthetic_acvt(len(seqs), n_layers=40, n_embd=32, n_probe=probe_tokens, mode_shift=shift)

    monkeypatch.setattr(cc, "run_engine_tap_chunked", _fake_tap_chunked)

    smoke_calls = []

    def _fake_smoke(engine, pack, part_path, l_start, l_end, prompt_ids, decode, extra_args=(), engram=None, **kw):
        smoke_calls.append({"extra_args": list(extra_args), "kw": dict(kw), "l_start": l_start, "l_end": l_end})
        return "東京の天気は晴れで、外出するのにちょうどよい気温です。散歩を楽しみましょう。"

    monkeypatch.setattr(cc, "smoke_generate", _fake_smoke)

    # Even if caller passes M5-style flags (--basis-mode per-block-v4, --apply-target branch_writes, --tap-rollout 24),
    # family=='ds4' must strictly guard and downgrade to per-layer / block_end / rollout=0 / no pass2.
    rc = cc.main([
        "--engine", str(tmp_path / "architec-ds4.exe"),
        "--pack", str(pack_dir),
        "--preset", "over_refusal",
        "--max-pairs", "8",
        "--max-anchors", "8",
        "--probe-tokens", "2",
        "--basis-mode", "per-block-v4",
        "--apply-target", "branch_writes",
        "--tap-rollout", "24",
        "--pass2-on-policy",
        "--extra-arg=--l2-gb",
        "--extra-arg=12.0",
        "--extra-arg=--engram-lru-mb",
        "--extra-arg=256",
        "--extra-arg=--no-l1-dynamic-promote",
        "--extra-arg=--no-dspark",
        "--extra-arg=--vram-reserve-gb",
        "--extra-arg=1.2",
        "--output", str(out_gguf),
        "--summary-json", str(summary_json),
    ])
    assert rc == 0, summary_json.read_text(encoding="utf-8") if summary_json.is_file() else "no summary"
    assert out_gguf.is_file()
    s = json.loads(summary_json.read_text(encoding="utf-8"))
    assert s["ok"] is True
    assert s["model_family"] == "ds4"
    assert s["basis_mode"] == "per-layer"
    assert s["apply_target"] == "block_end"
    assert s["tap_rollout"] == 0
    assert s["tap_rollout_thinking"] == 0
    assert s["pass2_on_policy_enabled"] is False
    assert s["rank"] in (1, 2)
    assert len(tap_calls) == 2
    for tc in tap_calls:
        assert tc["kw"].get("tap_rollout", 0) == 0
        assert "--native" not in tc["extra_args"]
        assert "--ple-gguf" not in tc["extra_args"]
        assert "--l2-gb" in tc["extra_args"]
    assert len(smoke_calls) == 1
    assert smoke_calls[0]["kw"].get("model_family") == "ds4"
    assert 8 <= smoke_calls[0]["l_start"] <= smoke_calls[0]["l_end"] <= 33
