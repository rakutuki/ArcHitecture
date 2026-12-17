# Origin: own (ArcHitecture)
"""Phase XT-2 unit & E2E tests:
  1. Multimodal-safe expert selection (text + 0.25*vis composite score + vision/vl_bias/tool protection floors
     + strict ascending original expert ID ordering + STRP v1 profile generation)
  2. Real `architec-ds4.exe --dump-router-stats` (text + Vision `GENI` separation) -> `tools/ds4_prune_experts.py`
     3-tensor synchronized slicing (`ffn_gate_inp.weight`, `exp_probs_b.bias`, `exp_probs_b_vl.bias`) +
     `experts.bin` byte-exact slicing + `model_config.json` update + DSpark untouched ->
     re-loading & running text + Vision inference + `--l2-gpu-split` on the pruned pack!
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import ds4_prune_experts as pruner  # noqa: E402


def _write_synthetic_sve(path: Path, n_tokens: int, d_model: int) -> None:
    """Write a valid SVE1 file matching `load_sve_concatenated` (5 int32 hdr: magic, n_tok, gh, gw, dim; f32 data)."""
    buf = bytearray()
    buf += struct.pack("<5i", 0x31455653, n_tokens, 1, 1, d_model)
    for t in range(n_tokens):
        for d in range(d_model):
            val = 0.05 * (((t * 17 + d * 3) % 19) - 9)
            buf += struct.pack("<f", val)
    path.write_bytes(bytes(buf))


def test_select_surviving_experts_multimodal_protection(tmp_path: Path):
    n_layers = 2
    n_expert = 16
    keep = 10
    # Construct layer 0 where:
    #   - experts 0..9 have high text weight
    #   - expert 14 has 0 text weight, high vision weight (must be protected by vis_protect_top)
    #   - expert 15 has 0 text & 0 vision weight, highest exp_probs_b_vl.bias (must be protected by vl_bias_protect_top)
    #   - expert 13 has 0 text & 0 vision weight, highest tool weight (must be protected by tool_protect_top)
    stats = {
        "n_layers": n_layers,
        "n_expert": n_expert,
        "expert_used": 6,
        "text_tokens": 1000,
        "vis_tokens": 200,
        "layers": [],
    }
    tool_stats = {
        "n_layers": n_layers,
        "n_expert": n_expert,
        "expert_used": 6,
        "text_tokens": 100,
        "vis_tokens": 0,
        "layers": [],
    }
    vl_biases = []
    for l in range(n_layers):
        tc = [100 - e * 5 if e < 12 else 0 for e in range(n_expert)]
        tw = [float(c) * 0.25 for c in tc]
        vc = [0] * n_expert
        vw = [0.0] * n_expert
        vc[14] = 80
        vw[14] = 40.0
        stats["layers"].append({
            "layer": l, "text_counts": tc, "text_wsum": tw, "vis_counts": vc, "vis_wsum": vw,
        })
        ttc = [0] * n_expert
        ttw = [0.0] * n_expert
        ttc[13] = 50
        ttw[13] = 25.0
        tool_stats["layers"].append({
            "layer": l, "text_counts": ttc, "text_wsum": ttw, "vis_counts": [0] * n_expert, "vis_wsum": [0.0] * n_expert,
        })
        vlb = [0.0] * n_expert
        vlb[15] = 9.5
        vl_biases.append(vlb)

    plan = pruner.select_surviving_experts(
        stats,
        vl_biases,
        keep_experts=keep,
        vis_weight=0.25,
        vis_protect_top=1,
        vl_bias_protect_top=1,
        tool_stats=tool_stats,
        tool_protect_top=1,
    )
    assert plan["keep_experts"] == keep
    for l in range(n_layers):
        kept = plan["layers"][l]["kept_ids"]
        assert len(kept) == keep
        # Strict ascending original ID order
        assert kept == sorted(set(kept))
        # Vision, VL-bias, and Tool protected experts MUST survive despite zero text counts
        assert 14 in kept, f"L{l} vision-protected expert 14 dropped"
        assert 15 in kept, f"L{l} vl-bias-protected expert 15 dropped"
        assert 13 in kept, f"L{l} tool-protected expert 13 dropped"
        # Lowest text-only experts (e.g., 10, 11, 12) should be pruned
        assert 12 not in kept

    # Verify STRP v1 profile output integrity
    strp_path = tmp_path / "expert-profile-init.bin"
    pinfo = pruner.write_strp_profile_from_plan(strp_path, plan, min_per_layer=0)
    assert pinfo["pairs"] == n_layers * keep
    assert pinfo["rank_by"] == "text_counts"
    assert pinfo["min_per_layer"] == 0
    raw = strp_path.read_bytes()
    assert raw[:4] == b"STRP"
    ver, nl, ne, npairs, nranked = struct.unpack_from("<5I", raw, 4)
    assert (ver, nl, ne, npairs, nranked) == (1, n_layers, keep, n_layers * keep, n_layers * keep)


def test_strp_pure_text_counts_global_knapsack_and_manifest_rebuild(tmp_path: Path):
    """Phase XT-4 Step 1:
    1. Vision-only experts survive pruning (via vis_protect_top) but MUST NOT pollute top L1 STRP slots.
    2. With min_per_layer=0, global descending text_counts preserves cross-layer Zipf skew.
    3. `rebuild_strp_profile_from_manifest()` reproduces byte-exact STRP v1 without repacking dense/experts.
    """
    n_layers = 2
    n_expert = 10
    keep = 6
    # Layer 0 has 5 very hot text experts (counts 500..460) and 1 pure vision expert (e=9, text=0, vis=9999)
    # Layer 1 has mild text experts (counts 50..10) and 1 pure vision expert (e=9, text=0, vis=9999)
    stats = {
        "n_layers": n_layers,
        "n_expert": n_expert,
        "expert_used": 2,
        "text_tokens": 5000,
        "vis_tokens": 500,
        "layers": [
            {
                "layer": 0,
                "text_counts": [500, 490, 480, 470, 460, 5, 4, 3, 2, 0],
                "text_wsum":   [250.0, 245.0, 240.0, 235.0, 230.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                "vis_counts":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 9999],
                "vis_wsum":    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5000.0],
            },
            {
                "layer": 1,
                "text_counts": [50, 40, 30, 20, 10, 5, 4, 3, 2, 0],
                "text_wsum":   [25.0, 20.0, 15.0, 10.0, 5.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                "vis_counts":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 9999],
                "vis_wsum":    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5000.0],
            },
        ],
    }
    vl_biases = [[0.0] * n_expert for _ in range(n_layers)]
    plan = pruner.select_surviving_experts(
        stats, vl_biases, keep_experts=keep, vis_weight=0.25, vis_protect_top=1, vl_bias_protect_top=0,
    )
    # Vision expert 9 MUST survive in both layers (new index = 5)
    for l in range(n_layers):
        assert plan["layers"][l]["kept_ids"] == [0, 1, 2, 3, 4, 9]

    p_opt = tmp_path / "strp_opt.bin"
    pruner.write_strp_profile_from_plan(p_opt, plan, min_per_layer=0, rank_by="text_counts")
    raw = p_opt.read_bytes()
    pairs = [struct.unpack_from("<2H", raw, 24 + 4 * i) for i in range(n_layers * keep)]

    # Top 5 global slots MUST ALL come from hot Layer 0 (text_counts 500..460), proving Zipf skew is preserved!
    assert pairs[:5] == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
    # Next 5 come from Layer 1 (text_counts 50..10)
    assert pairs[5:10] == [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]
    # Pure vision experts (new_id == 5, text_counts == 0) MUST sit at the very bottom!
    assert set(pairs[10:]) == {(0, 5), (1, 5)}

    # Legacy composite ranking would have put vision expert (0,5) and (1,5) near the top — verify contrast
    p_old = tmp_path / "strp_old.bin"
    pruner.write_strp_profile_from_plan(p_old, plan, min_per_layer=2, rank_by="composite")
    old_pairs = [struct.unpack_from("<2H", p_old.read_bytes(), 24 + 4 * i) for i in range(n_layers * keep)]
    assert (0, 5) in old_pairs[:4] or (1, 5) in old_pairs[:4]

    # Verify rebuild_strp_profile_from_manifest produces byte-identical output without repacking
    stats_path = tmp_path / "stats.json"
    manifest_path = tmp_path / "pruning_manifest.json"
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    manifest_path.write_text(json.dumps({
        "keep_experts": keep,
        "layers": [{"layer": l, "kept_ids": plan["layers"][l]["kept_ids"]} for l in range(n_layers)],
    }), encoding="utf-8")
    p_rebuilt = tmp_path / "strp_rebuilt.bin"
    info = pruner.rebuild_strp_profile_from_manifest(
        manifest_path, [stats_path], p_rebuilt, min_per_layer=0, rank_by="text_counts",
    )
    assert info["pairs"] == n_layers * keep
    assert p_rebuilt.read_bytes() == raw


def _mk_stats(n_layers: int, n_expert: int, tokens: int, counts: list[list[int]]) -> dict:
    return {
        "n_layers": n_layers, "n_expert": n_expert, "expert_used": 2, "text_tokens": tokens, "vis_tokens": 0,
        "layers": [
            {"layer": l, "text_counts": list(counts[l]), "text_wsum": [c * 0.5 for c in counts[l]],
             "vis_counts": [0] * n_expert, "vis_wsum": [0.0] * n_expert}
            for l in range(n_layers)
        ],
    }


def _read_strp_pairs(path: Path, n: int) -> list[tuple[int, int]]:
    raw = path.read_bytes()
    assert raw[:4] == b"STRP"
    return [struct.unpack_from("<2H", raw, 24 + 4 * i) for i in range(n)]


def _hit(pairs, counts, tokens_total=None) -> float:
    tot = sum(sum(c) for c in counts)
    return sum(counts[l][e] for l, e in pairs) / tot


_A_COUNTS = [[5000, 4000, 3000, 2000, 100, 100, 50, 10], [4800, 3900, 2900, 1900, 120, 90, 40, 5]]
_B_COUNTS = [[10, 10, 10, 10, 900, 800, 20, 5], [8, 8, 8, 8, 880, 790, 15, 5]]


def test_domain_balanced_strp_keeps_minority_domain_hot_experts(tmp_path: Path):
    """Phase XT-5: domain A has 10x more tokens than B. Plain text_counts pushes B's hot experts (4, 5) out of the
    L1 cut-off (top-8 of 16); token-normalised `balanced_freq` keeps them in and equalises both domains' hit rates."""
    sa = tmp_path / "a.json"
    sb = tmp_path / "b.json"
    sa.write_text(json.dumps(_mk_stats(2, 8, 10000, _A_COUNTS)), encoding="utf-8")
    sb.write_text(json.dumps(_mk_stats(2, 8, 1000, _B_COUNTS)), encoding="utf-8")

    plain = tmp_path / "plain.bin"
    info_p = pruner.rebuild_strp_profile_from_manifest(None, [sa, sb], plain)
    assert info_p["rank_by"] == "text_counts" and info_p["stats_mode"] == "identity"
    plain_top = set(_read_strp_pairs(plain, 16)[:8])
    assert plain_top == {(l, e) for l in range(2) for e in range(4)}  # all A; B's hot experts evicted

    bal = tmp_path / "bal.bin"
    info_b = pruner.rebuild_strp_profile_from_manifest(
        None, None, bal, domain_specs=[("en", 1.0, [sa]), ("ja", 1.0, [sb])])
    assert info_b["rank_by"] == "balanced_freq"  # default when domain stats are given
    bal_top = _read_strp_pairs(bal, 16)[:8]
    assert {(0, 4), (0, 5), (1, 4), (1, 5)} <= set(bal_top)
    assert {d["name"] for d in info_b["domains"]} == {"en", "ja"}

    hp_a, hp_b = _hit(_read_strp_pairs(plain, 16)[:8], _A_COUNTS), _hit(_read_strp_pairs(plain, 16)[:8], _B_COUNTS)
    hb_a, hb_b = _hit(bal_top, _A_COUNTS), _hit(bal_top, _B_COUNTS)
    assert min(hb_a, hb_b) > min(hp_a, hp_b)
    assert abs(hb_a - hb_b) < abs(hp_a - hp_b)

    # Weight normalisation: (1,1) == (5,5); non-positive weights are rejected.
    bal2 = tmp_path / "bal2.bin"
    pruner.rebuild_strp_profile_from_manifest(None, None, bal2, domain_specs=[("en", 5.0, [sa]), ("ja", 5.0, [sb])])
    assert bal2.read_bytes() == bal.read_bytes()
    with pytest.raises(ValueError):
        pruner.merge_domain_balanced_router_stats([("en", 0.0, [sa]), ("ja", 1.0, [sb])])
    with pytest.raises(ValueError):
        pruner.merge_domain_balanced_router_stats([("en", -1.0, [sa])])

    merged = pruner.merge_domain_balanced_router_stats([("en", 1.0, [sa]), ("ja", 3.0, [sb])])
    assert abs(sum(d["weight"] for d in merged["domains"]) - 1.0) < 1e-12
    assert merged["layers"][0]["balanced_freq"][4] == pytest.approx(0.25 * 100 / 10000 + 0.75 * 900 / 1000)


def test_domain_balanced_strp_supports_384_style_and_320_style_stats(tmp_path: Path):
    """Stats over the ORIGINAL expert space are sliced by manifest kept_ids; stats already in the pruned (final) ID
    space map identity. Both must produce the same STRP. Also exercises the `--domain-stats` CLI."""
    ne, keep = 10, 6
    kept = [[0, 2, 3, 5, 7, 8], [1, 2, 4, 5, 6, 9]]
    a_full = [[400, 3, 300, 200, 2, 100, 1, 90, 80, 0], [5, 300, 250, 4, 200, 150, 120, 3, 2, 100]]
    b_full = [[10, 1, 40, 60, 0, 90, 1, 50, 70, 0], [0, 30, 20, 1, 80, 60, 40, 0, 1, 90]]
    manifest = tmp_path / "pruning_manifest.json"
    manifest.write_text(json.dumps({
        "keep_experts": keep, "orig_n_expert": ne,
        "layers": [{"layer": l, "kept_ids": kept[l]} for l in range(2)],
    }), encoding="utf-8")

    def write(name, tokens, counts, ids=None):
        c = counts if ids is None else [[counts[l][e] for e in ids[l]] for l in range(2)]
        p = tmp_path / name
        p.write_text(json.dumps(_mk_stats(2, len(c[0]), tokens, c)), encoding="utf-8")
        return p

    fa, fb = write("a384.json", 8000, a_full), write("b384.json", 800, b_full)
    pa, pb = write("a320.json", 8000, a_full, kept), write("b320.json", 800, b_full, kept)

    out_full = tmp_path / "full.bin"
    out_pruned = tmp_path / "pruned.bin"
    i1 = pruner.rebuild_strp_profile_from_manifest(
        manifest, None, out_full, domain_specs=[("en", 1.0, [fa]), ("ja", 1.0, [fb])])
    i2 = pruner.rebuild_strp_profile_from_manifest(
        manifest, None, out_pruned, domain_specs=[("en", 1.0, [pa]), ("ja", 1.0, [pb])])
    assert i1["stats_mode"] == "slice_by_manifest" and i2["stats_mode"] == "identity"
    assert i1["n_expert"] == i2["n_expert"] == keep
    assert out_full.read_bytes() == out_pruned.read_bytes()

    # CLI: --manifest optional, --router-stats not required with --domain-stats, rank_by defaults to balanced_freq.
    out_cli = tmp_path / "cli.bin"
    rc = pruner.main(["--rebuild-profile-only", "--out-profile", str(out_cli),
                      "--domain-stats", f"en:1:{pa}", "--domain-stats", f"ja:1:{pb}"])
    assert rc == 0 and out_cli.read_bytes() == out_pruned.read_bytes()
    out_cli2 = tmp_path / "cli2.bin"
    rc = pruner.main(["--rebuild-profile-only", "--manifest", str(manifest), "--out-profile", str(out_cli2),
                      "--domain-stats", f"en:1:{fa}", "--domain-stats", f"ja:1:{fb}"])
    assert rc == 0 and out_cli2.read_bytes() == out_pruned.read_bytes()

    with pytest.raises(ValueError):  # stats matching neither keep_experts nor orig_n_expert
        bad = write("bad.json", 100, [[1] * 8, [1] * 8])
        pruner.rebuild_strp_profile_from_manifest(manifest, None, tmp_path / "bad.bin", domain_specs=[("x", 1.0, [bad])])


def test_domain_hit_preview_reports_each_domain_and_equal_mean(tmp_path: Path):
    n_layers, k = 4, 700  # 2800 pairs >= 2734 so all three L1 caps are reported
    def counts(skew):
        return [[(1 + ((l * 131 + e * 17 + skew) % 97)) * (700 - e) // 7 for e in range(k)] for l in range(n_layers)]
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(_mk_stats(n_layers, k, 50000, counts(0))), encoding="utf-8")
    pb.write_text(json.dumps(_mk_stats(n_layers, k, 5000, counts(31))), encoding="utf-8")
    info = pruner.rebuild_strp_profile_from_manifest(
        None, None, tmp_path / "o.bin", domain_specs=[("en", 1.0, [pa]), ("ja", 1.0, [pb])])
    prev = info["domain_hit_preview"]
    assert set(prev) == {"en", "ja", "equal_mean"}
    for name in ("en", "ja", "equal_mean"):
        assert set(prev[name]) == {"l1_2131_pct", "l1_2620_pct", "l1_2734_pct"}
        assert 0.0 < prev[name]["l1_2131_pct"] <= prev[name]["l1_2620_pct"] <= prev[name]["l1_2734_pct"] <= 100.0
    assert prev["equal_mean"]["l1_2131_pct"] == pytest.approx(
        (prev["en"]["l1_2131_pct"] + prev["ja"]["l1_2131_pct"]) / 2, abs=1e-3)


def test_dump_router_stats_text_and_vision_and_prune_e2e(tmp_path: Path):
    """End-to-end synthetic verification:
    1) Collect text + Vision (`GENI`) router stats via `architec-ds4 --serve --dump-router-stats`
    2) Prune experts via `tools/ds4_prune_experts.py` and verify 1-byte exact slicing of all 3 dense router tensors
       and `experts.bin`, plus DSpark config preservation
    3) Load pruned pack back into `architec-ds4` with `--l2-gpu-split 0.25` and run text + Vision inference cleanly.
    """
    import test_ds4_sycl_e2e as sycl_e2e

    exe = sycl_e2e._find_bin("architec-ds4")
    if exe is None:
        pytest.skip("architec-ds4.exe not built")

    src_pack = tmp_path / "pack_src"
    src_pack.mkdir(parents=True, exist_ok=True)
    mirror = tmp_path / "mirror_src.bin"
    toks = sycl_e2e._build_synthetic_pack(src_pack, mirror)
    env = sycl_e2e._run_env()

    cfg_src = json.loads((src_pack / "model_config.json").read_text(encoding="utf-8"))
    ne_meta, ne_layers = pruner.parse_native_experts_txt(src_pack / "native_experts.txt")
    orig_n = ne_meta["n_expert"]
    n_layers = ne_meta["n_layers"]
    d_model = int(cfg_src.get("deepseek41.embedding_length", 256))
    # Preserve DSpark config key if present (or inject sentinel to verify preservation)
    cfg_src.setdefault("deepseek41.dspark.expert_count", 128)
    (src_pack / "model_config.json").write_text(json.dumps(cfg_src, indent=2), encoding="utf-8")

    # Create a synthetic SVE image embedding file (4 vision patch tokens)
    img_tok_id = 120
    sve_path = tmp_path / "img1.sve"
    _write_synthetic_sve(sve_path, 4, d_model)
    vis_prompt = [10, 11, img_tok_id, img_tok_id, img_tok_id, img_tok_id, 12, 13]

    stats_json = tmp_path / "router_stats.json"
    stats_mid = tmp_path / "router_stats_mid.json"
    cmd = [
        str(exe),
        "--pack-dir", str(src_pack),
        "--mirror-experts", str(mirror),
        "--l1-slots", "8",
        "--l2-gb", "0.02",
        "--max-ctx", "256",
        "--no-ced-prune",
        "--image-token-id", str(img_tok_id),
        "--dump-router-stats", str(stats_json),
        "--serve",
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", bufsize=1, env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        while True:
            ln = proc.stdout.readline()
            assert ln, f"serve exited early: {proc.stderr.read() if proc.stderr else ''}"
            if ln.startswith("READY"):
                break

        def send_and_wait_done(line: str) -> None:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            while True:
                out = proc.stdout.readline()
                assert out, f"EOF waiting for DONE: {proc.stderr.read() if proc.stderr else ''}"
                if out.startswith("ERR"):
                    raise AssertionError(f"serve ERR: {out.strip()}")
                if out.startswith("DONE"):
                    return

        send_and_wait_done("GEN 4 temp=0.0 " + ",".join(map(str, toks[:24])))
        send_and_wait_done(f"GENI 2 temp=0.0 {sve_path} " + ",".join(map(str, vis_prompt)))
        proc.stdin.write(f"DUMP_ROUTER_STATS {stats_mid}\n")
        proc.stdin.flush()
        while True:
            out = proc.stdout.readline()
            assert out
            if out.startswith("OK dump_router_stats"):
                break
            assert not out.startswith("ERR"), f"DUMP_ROUTER_STATS failed: {out}"
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=30)
        assert rc == 0, f"serve rc={rc} stderr={proc.stderr.read() if proc.stderr else ''}"
    finally:
        if proc.poll() is None:
            proc.kill()

    assert stats_mid.is_file() and stats_json.is_file()
    st = json.loads(stats_json.read_text(encoding="utf-8"))
    assert st["n_layers"] == n_layers
    assert st["n_expert"] == orig_n
    assert st["text_tokens"] > 0
    assert st["vis_tokens"] == 4, f"Expected 4 vision tokens, got {st['vis_tokens']}"
    assert len(st["layers"]) == n_layers
    for lobj in st["layers"]:
        assert sum(lobj["text_counts"]) == st["text_tokens"] * st["expert_used"]
        assert sum(lobj["vis_counts"]) == st["vis_tokens"] * st["expert_used"]
        assert sum(lobj["text_wsum"]) > 0.0
        assert sum(lobj["vis_wsum"]) > 0.0

    # Prune pack: keep_experts = max(st["expert_used"], orig_n - 2)
    keep_k = max(int(st["expert_used"]), orig_n - 2)
    assert keep_k < orig_n
    out_pack = tmp_path / "pack_pruned"
    out_mirror_dir = tmp_path / "mirror_pruned"
    summary = pruner.prune_pack(
        src_pack,
        out_pack,
        [stats_json],
        keep_experts=keep_k,
        vis_weight=0.25,
        vis_protect_top=2,
        vl_bias_protect_top=1,
        min_per_layer_profile=2,
        mirror_dir=out_mirror_dir,
        min_free_out_gib=0.01,
        min_free_mirror_gib=0.01,
        verbose=False,
    )
    assert summary["keep_experts"] == keep_k
    assert summary["dspark_expert_count"] == 128
    assert summary["dense"]["sliced_tensors"] == n_layers * 3

    manifest = json.loads((out_pack / "pruning_manifest.json").read_text(encoding="utf-8"))
    cfg_dst = json.loads((out_pack / "model_config.json").read_text(encoding="utf-8"))
    assert cfg_dst["deepseek41.expert_count"] == keep_k
    assert cfg_dst["deepseek41.dspark.expert_count"] == 128

    # Byte-exact verification of all 3 router dense tensors + experts.bin against source pack
    _, src_idx = pruner.parse_index_txt(src_pack / "index.txt")
    _, dst_idx = pruner.parse_index_txt(out_pack / "index.txt")
    src_by = {e["name"]: e for e in src_idx}
    dst_by = {e["name"]: e for e in dst_idx}
    with (src_pack / "dense.bin").open("rb") as sf, (out_pack / "dense.bin").open("rb") as df:
        for l in range(n_layers):
            kept = manifest["layers"][l]["kept_ids"]
            assert kept == sorted(set(kept)) and len(kept) == keep_k
            # 1. ffn_gate_inp.weight
            gn = f"blk.{l}.ffn_gate_inp.weight"
            s_ent, d_ent = src_by[gn], dst_by[gn]
            assert d_ent["dims"] == [s_ent["dims"][0], keep_k]
            rb = pruner.row_bytes_for_type(s_ent["type"], s_ent["dims"][0])
            sf.seek(s_ent["offset"])
            s_raw = sf.read(s_ent["nbytes"])
            df.seek(d_ent["offset"])
            d_raw = df.read(d_ent["nbytes"])
            for ni, oe in enumerate(kept):
                assert d_raw[ni * rb : (ni + 1) * rb] == s_raw[oe * rb : (oe + 1) * rb]
            # 2 & 3. exp_probs_b.bias & exp_probs_b_vl.bias
            for bn in [f"blk.{l}.exp_probs_b.bias", f"blk.{l}.exp_probs_b_vl.bias"]:
                se, de = src_by[bn], dst_by[bn]
                assert de["dims"] == [keep_k]
                sf.seek(se["offset"])
                sv = struct.unpack(f"<{orig_n}f", sf.read(se["nbytes"]))
                df.seek(de["offset"])
                dv = struct.unpack(f"<{keep_k}f", df.read(de["nbytes"]))
                assert list(dv) == [sv[oe] for oe in kept]

    # Byte-exact verification of experts.bin
    _, dst_ne_layers = pruner.parse_native_experts_txt(out_pack / "native_experts.txt")
    with (src_pack / "experts.bin").open("rb") as sf, (out_pack / "experts.bin").open("rb") as df:
        for l in range(n_layers):
            kept = manifest["layers"][l]["kept_ids"]
            stride = ne_layers[l]["stride_bytes"]
            for ni, oe in enumerate(kept):
                sf.seek(ne_layers[l]["offset"] + oe * stride)
                df.seek(dst_ne_layers[l]["offset"] + ni * stride)
                assert df.read(stride) == sf.read(stride)

    # Finally, load the PRUNED pack into real `architec-ds4.exe` with `--l2-gpu-split 0.25` and run text + Vision!
    cmd2 = [
        str(exe),
        "--pack-dir", str(out_pack),
        "--mirror-experts", str(out_mirror_dir / "experts.bin"),
        "--l1-slots", "4",
        "--l2-gb", "0.02",
        "--l2-gpu-split", "0.25",
        "--max-ctx", "256",
        "--no-ced-prune",
        "--image-token-id", str(img_tok_id),
        "--serve",
    ]
    p2 = subprocess.Popen(
        cmd2, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", bufsize=1, env=env,
    )
    try:
        assert p2.stdin is not None and p2.stdout is not None
        while True:
            ln = p2.stdout.readline()
            assert ln, f"pruned serve exited early: {p2.stderr.read() if p2.stderr else ''}"
            if ln.startswith("READY"):
                break
        for c in [
            "GEN 4 temp=0.0 " + ",".join(map(str, toks[:16])),
            f"GENI 2 temp=0.0 {sve_path} " + ",".join(map(str, vis_prompt)),
        ]:
            p2.stdin.write(c + "\n")
            p2.stdin.flush()
            while True:
                out = p2.stdout.readline()
                assert out
                assert not out.startswith("ERR"), f"pruned serve ERR: {out.strip()}"
                if out.startswith("DONE"):
                    break
        p2.stdin.write("QUIT\n")
        p2.stdin.flush()
        assert p2.wait(timeout=30) == 0
    finally:
        if p2.poll() is None:
            p2.kill()
