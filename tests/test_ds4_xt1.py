# Origin: own (ArcHitecture)
"""Phase XT-1 unit & cross-verification tests:
  1. tools/ds4_pack_engram_mxfp8.py 1-pass streaming packer on synthetic L01+L14 safetensors
  2. Exact bit-for-bit (0-ULP) cross-verification between Python reference dequant_mxfp8_row_f32
     and Xe2 SYCL `architec-ds4.exe --verify-mxfp8-bin` (including 0xFF UE8M0 & 0x7F/0xFF E4M3FN NaN guards)
  3. Synthetic 3-turn Turn Checkpoint ON vs OFF equivalence + fallback on prefix mismatch / RESET
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import ds4_pack_engram_mxfp8 as mxfp8  # noqa: E402


def _write_synthetic_safetensors(path: Path, layer_id: int, w_bytes: bytes, s_bytes: bytes, n_rows: int) -> None:
    assert len(w_bytes) == n_rows * 256
    assert len(s_bytes) == n_rows * 8
    header_obj = {
        f"layers.{layer_id}.engram.embed.weight": {
            "dtype": "F8_E4M3",
            "shape": [n_rows, 256],
            "data_offsets": [0, len(w_bytes)],
        },
        f"layers.{layer_id}.engram.embed.scale": {
            "dtype": "U8",
            "shape": [n_rows, 8],
            "data_offsets": [len(w_bytes), len(w_bytes) + len(s_bytes)],
        },
    }
    hdr_raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_raw)))
        f.write(hdr_raw)
        f.write(w_bytes)
        f.write(s_bytes)


def _find_architec_ds4() -> Path | None:
    for cand in [
        ROOT / "build" / "architec-ds4.exe",
        ROOT / "build-v3" / "architec-ds4.exe",
        ROOT / "build" / "Release" / "architec-ds4.exe",
    ]:
        if cand.is_file():
            return cand
    return None


def test_mxfp8_lut_edge_cases():
    # E4M3FN NaN guards (0x7F and 0xFF) -> 0.0f
    assert mxfp8.FP8_E4M3_LUT[0x7F] == 0.0
    assert mxfp8.FP8_E4M3_LUT[0xFF] == 0.0
    # E4M3FN exact checks: 0x38 = 1.0, 0x7E = 448.0, 0x01 = 2^-9, 0xB8 = -1.0
    assert mxfp8.FP8_E4M3_LUT[0x38] == 1.0
    assert mxfp8.FP8_E4M3_LUT[0x7E] == 448.0
    assert mxfp8.FP8_E4M3_LUT[0x01] == 1.0 / 512.0
    assert mxfp8.FP8_E4M3_LUT[0xB8] == -1.0
    # UE8M0 checks: 127 -> 1.0, 128 -> 2.0, 0 -> 2^-127, 255 -> 0.0 (NaN guard)
    assert mxfp8.UE8M0_LUT[127] == 1.0
    assert mxfp8.UE8M0_LUT[128] == 2.0
    assert mxfp8.UE8M0_LUT[0] == struct.unpack("<f", struct.pack("<I", 0x00400000))[0]
    assert mxfp8.UE8M0_LUT[255] == 0.0


def test_mxfp8_streaming_packer_and_sycl_zero_error(tmp_path: Path):
    n1, n14 = 48, 32
    # Normal finite UE8M0 range + 0xFF NaN guard (2^-111 .. 2^113 keeps all 256 F8_E4M3FN values normal finite FP32)
    scales_cycle = [16, 64, 118, 126, 127, 128, 133, 240, 255]

    def make_layer(n_rows: int, seed: int):
        wb = bytearray(n_rows * 256)
        sb = bytearray(n_rows * 8)
        for r in range(n_rows):
            for d in range(256):
                wb[r * 256 + d] = (d + r * 19 + seed) & 0xFF
            for g in range(8):
                sb[r * 8 + g] = scales_cycle[(r + g + seed) % len(scales_cycle)]
        return bytes(wb), bytes(sb)

    w1, s1 = make_layer(n1, 3)
    w14, s14 = make_layer(n14, 11)
    p1 = tmp_path / "model-00047-of-00048.safetensors"
    p14 = tmp_path / "model-00048-of-00048.safetensors"
    _write_synthetic_safetensors(p1, 1, w1, s1, n1)
    _write_synthetic_safetensors(p14, 14, w14, s14, n14)

    out_bin = tmp_path / "engram_mxfp8.bin"
    summary = mxfp8.pack_engram_mxfp8(p1, p14, out_bin, chunk_rows=13, verify_samples=16, verbose=False)
    assert summary["n_rows_l01"] == n1
    assert summary["n_rows_l14"] == n14
    assert summary["n_rows_total"] == n1 + n14
    assert summary["row_bytes"] == 264
    assert summary["table_offset"] == 4096
    assert out_bin.stat().st_size == 4096 + (n1 + n14) * 264

    # Cross-verify against Xe2 SYCL `architec-ds4.exe --verify-mxfp8-bin` when built
    import test_ds4_sycl_e2e as sycl_e2e

    exe = _find_architec_ds4()
    if exe is None:
        pytest.skip("architec-ds4.exe not built yet")
    gpu_out = tmp_path / "gpu_dequant.f32"
    r = subprocess.run(
        [str(exe), "--verify-mxfp8-bin", str(out_bin), "--verify-mxfp8-out", str(gpu_out)],
        capture_output=True, text=True, env=sycl_e2e._run_env(), timeout=60,
    )
    assert r.returncode == 0, f"stderr={r.stderr}\nstdout={r.stdout}"
    gpu_raw = gpu_out.read_bytes()
    n_tot = n1 + n14
    assert len(gpu_raw) == n_tot * 256 * 4
    gpu_vals = struct.unpack(f"<{n_tot * 256}f", gpu_raw)

    packed_data = out_bin.read_bytes()[4096:]
    for row_idx in range(n_tot):
        row_bytes = packed_data[row_idx * 264 : (row_idx + 1) * 264]
        ref_vals = mxfp8.dequant_mxfp8_row_f32(row_bytes)
        got_slice = gpu_vals[row_idx * 256 : (row_idx + 1) * 256]
        for d in range(256):
            # Exact IEEE-754 zero-error match (allow +0.0 == -0.0)
            assert got_slice[d] == ref_vals[d], f"row={row_idx} d={d} got={got_slice[d]} ref={ref_vals[d]}"


def _run_serve_session(exe: Path, pack_dir: Path, mirror: Path, extra_args: list[str], commands: list[str], env: dict) -> list[dict]:
    """Run an interactive `--serve` session over live stdin/stdout pipes and collect parsed per-GEN results."""
    cmd = [
        str(exe),
        "--pack-dir", str(pack_dir),
        "--mirror-experts", str(mirror),
        "--l1-slots", "16",
        "--l2-gb", "0.02",
        "--max-ctx", "256",
        "--prefill-chunk", "16",
        "--no-xmx-prefill",
        "--serve",
        *extra_args,
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
        env=env,
    )
    results = []
    try:
        assert proc.stdin is not None and proc.stdout is not None
        while True:
            line = proc.stdout.readline()
            if not line:
                err_txt = proc.stderr.read() if proc.stderr else ""
                raise AssertionError(f"serve exited before READY\nstderr:\n{err_txt[-1500:]}")
            if line.startswith("READY"):
                break

        for c in commands:
            proc.stdin.write(c + "\n")
            proc.stdin.flush()
            if c.strip() == "RESET":
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise AssertionError("serve EOF waiting for OK reset")
                    if line.startswith("OK reset"):
                        break
                continue

            cur_tokens: list[int] = []
            cur_reused = 0
            while True:
                line = proc.stdout.readline()
                if not line:
                    err_txt = proc.stderr.read() if proc.stderr else ""
                    raise AssertionError(f"serve EOF during command {c[:40]}\nstderr:\n{err_txt[-1500:]}")
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0] == "T" and len(parts) >= 2:
                    cur_tokens.append(int(parts[1]))
                elif parts[0] == "RESUME" and len(parts) >= 2:
                    cur_reused = int(parts[1])
                elif parts[0] == "DONE":
                    reused_col = int(parts[8]) if len(parts) > 8 else cur_reused
                    results.append({
                        "tokens": cur_tokens,
                        "reused": reused_col,
                        "resume_line": cur_reused,
                        "prompt": int(parts[2]) if len(parts) > 2 else 0,
                        "generated": int(parts[1]) if len(parts) > 1 else len(cur_tokens),
                    })
                    break
                elif parts[0] == "ERR":
                    raise AssertionError(f"serve returned ERR: {line.strip()}")

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=30)
        if rc != 0:
            err_txt = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"serve rc={rc}\nstderr:\n{err_txt[-1500:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
    return results


def test_turn_checkpoint_3turn_exact_and_fallbacks(tmp_path: Path):
    """Verify 3-turn multi-turn (both drop_thinking=True pre-think rewind and Tool Calling continuation),
    prefix mismatch fallback, and explicit RESET produce 100% exact token-ID match vs full re-prefill."""
    import test_ds4_sycl_e2e as sycl_e2e

    exe = sycl_e2e._find_bin("architec-ds4")
    if exe is None:
        pytest.skip("architec-ds4.exe not built")

    pack_dir = tmp_path / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    mirror = tmp_path / "mirror_experts.bin"
    sycl_e2e._build_synthetic_pack(pack_dir, mirror)
    env = sycl_e2e._run_env()

    # Build a 3-turn sequence where:
    #   Turn 1: base prefix (20 tokens) + <think> (tok 99)
    #   Turn 2 (drop_thinking=True): base prefix (20 tokens) + </think>(98) + asst1(6 toks) + tool_res1(8 toks) + <think>(99)
    #   Turn 3 (Tool continuation, drop_thinking=False): Turn 2 prefix + generated + tool_res2(6 toks) + <think>(99)
    #   Turn 4 (Prefix mismatch): completely different prefix -> must safely fall back with reused == 0
    #   Turn 5 (Explicit RESET): RESET + repeat Turn 1 -> must have reused == 0
    base = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
    t1_prompt = base + [99]  # ends with <think>
    t2_prompt = base + [98, 41, 42, 43, 44, 45, 46, 51, 52, 53, 54, 55, 56, 57, 58, 99]

    # First run OFF (full re-prefill reference) on Turn 1 & Turn 2 to capture exact Turn 2 generated tokens
    ref_12 = _run_serve_session(
        exe, pack_dir, mirror, ["--no-turn-checkpoint"],
        [
            "GEN 6 temp=0.0 " + ",".join(map(str, t1_prompt)),
            "GEN 6 temp=0.0 " + ",".join(map(str, t2_prompt)),
        ],
        env,
    )
    assert len(ref_12) == 2
    assert ref_12[0]["reused"] == 0 and ref_12[1]["reused"] == 0

    # Turn 3 continues directly after Turn 2's generated tokens (tool calling continuation)
    t3_prompt = t2_prompt + ref_12[1]["tokens"] + [61, 62, 63, 64, 65, 66, 99]
    t4_mismatch = [70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 99]

    cmds = [
        "GEN 6 temp=0.0 " + ",".join(map(str, t1_prompt)),
        "GEN 6 temp=0.0 " + ",".join(map(str, t2_prompt)),
        "GEN 6 temp=0.0 " + ",".join(map(str, t3_prompt)),
        "GEN 6 temp=0.0 " + ",".join(map(str, t4_mismatch)),
        "RESET",
        "GEN 6 temp=0.0 " + ",".join(map(str, t1_prompt)),
    ]

    ref = _run_serve_session(exe, pack_dir, mirror, ["--no-turn-checkpoint"], cmds, env)
    got = _run_serve_session(exe, pack_dir, mirror, ["--turn-checkpoint", "1"], cmds, env)
    assert len(ref) == 5 and len(got) == 5

    # 100% exact token-ID match on ALL 5 turns!
    for i in range(5):
        assert got[i]["tokens"] == ref[i]["tokens"], f"Turn {i+1} mismatch: got={got[i]['tokens']} ref={ref[i]['tokens']}"

    # Verify Turn 2 hit the pre-think checkpoint (reused == len(base) == 20)
    assert got[0]["reused"] == 0
    assert got[1]["reused"] == len(base), f"Expected Turn 2 pre-think reuse={len(base)}, got {got[1]['reused']}"
    # Verify Turn 3 hit the Turn 2 end checkpoint (reused >= len(t2_prompt))
    assert got[2]["reused"] >= len(t2_prompt), f"Expected Turn 3 continuation reuse>={len(t2_prompt)}, got {got[2]['reused']}"
    # Verify Turn 4 (prefix mismatch) and Turn 5 (after RESET) fell back cleanly with reused == 0
    assert got[3]["reused"] == 0
    assert got[4]["reused"] == 0


def test_dual_queue_dma_on_vs_off_exact(tmp_path: Path):
    """Verify Dual-Queue Copy Engine ON vs OFF produces 100% bit-exact greedy tokens on synthetic pack."""
    import test_ds4_sycl_e2e as sycl_e2e

    exe = sycl_e2e._find_bin("architec-ds4")
    if exe is None:
        pytest.skip("architec-ds4.exe not built")

    pack_dir = tmp_path / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    mirror = tmp_path / "mirror_experts.bin"
    toks = sycl_e2e._build_synthetic_pack(pack_dir, mirror)
    tok_file = tmp_path / "prompt.txt"
    tok_file.write_text(" ".join(map(str, toks)), encoding="utf-8")
    env = sycl_e2e._run_env()

    out_off = tmp_path / "dq_off.json"
    out_on = tmp_path / "dq_on.json"
    for flag, out_p in [("--no-dual-queue-dma", out_off), ("--dual-queue-dma", out_on)]:
        args = [
            str(exe),
            "--pack-dir", str(pack_dir),
            "--mirror-experts", str(mirror),
            "--l1-slots", "8",
            "--l2-gb", "0.02",
            "--max-ctx", "256",
            "--bench-decode", str(tok_file),
            "--decode-steps", "12",
            "--out-json", str(out_p),
        ]
        if flag == "--no-dual-queue-dma":
            args.append(flag)
        else:
            args.extend([flag, "1"])
        r = subprocess.run(args, capture_output=True, text=True, env=env, timeout=180)
        assert r.returncode == 0, f"{flag} failed: {r.stderr[-1000:]}"

    j_off = json.loads(out_off.read_text(encoding="utf-8"))
    j_on = json.loads(out_on.read_text(encoding="utf-8"))
    assert j_on["generated_tokens"] == j_off["generated_tokens"]
    assert j_on["dual_queue_dma"] is True
    assert j_off["dual_queue_dma"] is False
    assert j_on["dma_h2d_banks"] > 0

