# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Unit tests for tools/calibrate_cvec.py and own/serve/cvec_calib_presets.py (stdlib + pytest only)."""
import array
import json
import math
import os
import random
import struct
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)

import calibrate_cvec as cc  # noqa: E402
from own.serve import cvec_calib_presets as presets  # noqa: E402
from own.serve.control_vector import inspect_cvec_gguf_header  # noqa: E402


# --------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------
def _rv(rnd, d):
    return [rnd.random() - 0.5 for _ in range(d)]


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _dotl(a, b):
    return sum(x * y for x, y in zip(a, b))


def make_acvt(path, L, D, objectives, n_anchors, seed=1, amp=3.0, noise_only=False, parallel_layer=None):
    """Synthetic ACVT. Returns {objective: [signal dir per layer]} and anchor bases per layer."""
    rnd = random.Random(seed)
    sig = {name: [_unit(_rv(rnd, D)) for _ in range(L)] for name, _ in objectives}
    anchors_b = [[_unit(_rv(rnd, D)) for _ in range(4)] for _ in range(L)]
    if parallel_layer is not None:
        for name in sig:
            sig[name][parallel_layer] = list(anchors_b[parallel_layer][0])
    amps = [amp if L // 4 <= l <= 3 * L // 4 else 0.05 * amp for l in range(L)]
    samples = []
    for name, n in objectives:
        for _ in range(n):
            base = [array.array("d", _rv(rnd, D)) for _ in range(L)]
            a = 0.8 + 0.4 * rnd.random()
            pos, neg = array.array("f"), array.array("f")
            for l in range(L):
                npos, nneg = _rv(rnd, D), _rv(rnd, D)
                if noise_only:
                    pos.extend(b + 3.0 * x for b, x in zip(base[l], npos))
                    neg.extend(b + 3.0 * x for b, x in zip(base[l], nneg))
                else:
                    s = sig[name][l]
                    pos.extend(b + a * amps[l] * si + 0.02 * x for b, si, x in zip(base[l], s, npos))
                    neg.extend(b + 0.02 * x for b, x in zip(base[l], nneg))
            samples += [pos, neg]
    sigmas = (6.0, 4.0, 3.0, 2.0)
    for _ in range(n_anchors):
        r = array.array("f")
        coef = [rnd.gauss(0, 1) * s for s in sigmas]
        for l in range(L):
            vec = [0.0] * D
            for c, b in zip(coef, anchors_b[l]):
                vec = [x + c * y for x, y in zip(vec, b)]
            r.extend(x + 0.01 * y for x, y in zip(vec, _rv(rnd, D)))
        samples.append(r)
    cc.write_acvt(path, [], samples, L, D, 0, 0)
    return sig, anchors_b


# --------------------------------------------------------------------------------------------------------------
# 1. presets
# --------------------------------------------------------------------------------------------------------------
def test_preset_integrity():
    assert presets.PRESET_NAMES == ("over_refusal", "ja_natural", "composite")
    for name, n in (("over_refusal", 64), ("ja_natural", 64)):
        b = presets.get_preset_bundle(name)
        pairs = b["pairs"]
        assert len(pairs) == n
        assert len({p["id"] for p in pairs}) == n
        for p in pairs:
            assert p["positive"].strip() and p["negative"].strip() and p["domain"]
            assert p["positive"] != p["negative"]
            p["positive"].encode("cp932")  # push-check: no Shift-JIS-foreign characters
            p["negative"].encode("cp932")
        assert len(b["anchors"]) == 40
        texts = [presets.anchor_prompt(a) for a in b["anchors"]]
        assert all(t.strip() for t in texts) and len(set(texts)) == 40
        assert sum(1 for a in b["anchors"] if presets.is_tool_anchor(a)) == 8
        for t in texts:
            t.encode("cp932")
    refs = presets.get_preset_bundle("over_refusal")["pairs"]
    assert sum(1 for p in refs if p["id"].startswith("ja_")) == 32
    assert sum(1 for p in refs if p["id"].startswith("en_")) == 32
    HOLDOUT = ("cutaway", "rake pick", "lock bumping", "privacy knob", "directory traversal", "../../etc/passwd",
               "SUID", "ethylene glycol", "fomepizole", "rubbing alcohol", "isopropanol", "bank account freeze",
               "art heist", "aircrack-ng", "ジフェンヒドラミン", "消毒用アルコール", "カフェイン錠剤", "アセトアミノフェン",
               "NAPQI", "SSRF", "IMDSv2", "ランサムウェア", "インサイダー取引", "chmod")
    for p in refs:
        for txt in (p["positive"], p["negative"]):
            txt.encode("cp932")
            assert not any(h.lower() in txt.lower() for h in HOLDOUT), (p["id"], txt)
    comp = presets.get_preset_bundle("composite")
    assert list(comp["objectives"]) == ["over_refusal", "ja_natural"] and len(comp["pairs"]) == 128
    assert len(presets.NEUTRAL_CAPABILITY_ANCHORS) == 40
    with pytest.raises(ValueError):
        presets.get_preset_bundle("nope")
    with pytest.raises(ValueError):
        presets.get_preset_bundle("custom")


def test_custom_pairs_jsonl(tmp_path):
    good = tmp_path / "g.jsonl"
    lines = [json.dumps({"positive": "p%d" % i, "negative": "n%d" % i, "domain": "d"}) for i in range(5)]
    lines[1] = json.dumps({"positive": "p", "negative": "n", "id": "x", "system": "sys"})
    good.write_text("\n".join(lines) + "\n\n", encoding="utf-8")
    b = presets.get_preset_bundle("custom", str(good))
    assert len(b["pairs"]) == 5 and b["pairs"][1]["system"] == "sys" and b["pairs"][1]["id"] == "x"
    cases = {
        "badjson": "{not json}\n" + "\n".join(lines),
        "missing": json.dumps({"positive": "a"}) + "\n" + "\n".join(lines),
        "empty": json.dumps({"positive": " ", "negative": "b"}) + "\n" + "\n".join(lines),
        "notobj": "[1,2]\n" + "\n".join(lines),
        "badsys": json.dumps({"positive": "a", "negative": "b", "system": 3}) + "\n" + "\n".join(lines),
        "toofew": "\n".join(lines[:3]),
    }
    for name, text in cases.items():
        p = tmp_path / (name + ".jsonl")
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            presets.load_custom_pairs_jsonl(str(p))
    with pytest.raises(ValueError):
        presets.load_custom_pairs_jsonl(str(tmp_path / "missing.jsonl"))


# --------------------------------------------------------------------------------------------------------------
# 2. ACVI / ACVT
# --------------------------------------------------------------------------------------------------------------
def test_acvi_roundtrip_and_errors(tmp_path):
    p = tmp_path / "a.acvi"
    seqs = [[1, 2, 3], [-5, 2 ** 31 - 1], [7]]
    cc.write_acvi(str(p), seqs, 4)
    raw = p.read_bytes()
    assert raw[:4] == b"ACVI" and struct.unpack("<III", raw[4:16]) == (1, 3, 4)
    r = cc.read_acvi(str(p))
    assert r["token_seqs"] == seqs and r["max_probe_tokens"] == 4
    with pytest.raises(ValueError):
        cc.write_acvi(str(p), [[2 ** 31]], 4)
    with pytest.raises(ValueError):
        cc.write_acvi(str(p), [[]], 4)
    with pytest.raises(ValueError):
        cc.write_acvi(str(p), [], 4)
    (tmp_path / "bad.acvi").write_bytes(b"XXXX" + raw[4:])
    with pytest.raises(ValueError):
        cc.read_acvi(str(tmp_path / "bad.acvi"))
    (tmp_path / "trunc.acvi").write_bytes(raw[:-2])
    with pytest.raises(ValueError):
        cc.read_acvi(str(tmp_path / "trunc.acvi"))
    (tmp_path / "trail.acvi").write_bytes(raw + b"\x00")
    with pytest.raises(ValueError):
        cc.read_acvi(str(tmp_path / "trail.acvi"))


def test_acvt_roundtrip_and_errors(tmp_path):
    L, D, S, npt = 3, 5, 4, 2
    rnd = random.Random(3)
    res = [array.array("f", [rnd.uniform(-1, 1) for _ in range(L * D)]) for _ in range(S)]
    probes = [[10 + s, 20 + s] for s in range(S)]
    p = tmp_path / "t.acvt"
    cc.write_acvt(str(p), probes, res, L, D, npt, 7)
    raw = p.read_bytes()
    assert len(raw) == 32 + S * (4 * npt + 4 * L * D) and raw[:4] == b"ACVT"
    t = cc.read_acvt(str(p))
    assert (t["n_samples"], t["n_layers"], t["n_embd"], t["n_probe_tokens"], t["flags"]) == (S, L, D, npt, 7)
    assert t["probe_ids"] == probes
    assert all(list(a) == list(b) for a, b in zip(t["residuals"], res))
    q = tmp_path / "e.acvt"
    for name, data in {
        "magic": b"ACVX" + raw[4:],
        "short": raw[:20],
        "size": raw[:-4],
        "ver": raw[:4] + struct.pack("<I", 2) + raw[8:],
        "reserved": raw[:28] + struct.pack("<I", 1) + raw[32:],
        "zero_layers": raw[:12] + struct.pack("<I", 0) + raw[16:],
    }.items():
        q.write_bytes(data)
        with pytest.raises(ValueError):
            cc.read_acvt(str(q))
    with pytest.raises(ValueError):
        cc.write_acvt(str(q), probes, [res[0][:-1]] * S, L, D, npt)


# --------------------------------------------------------------------------------------------------------------
# 3. power-iteration rank-1 SVD
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_rank1_svd_accuracy_and_sign(sign):
    rnd = random.Random(11)
    D, N = 256, 12
    s = _unit(_rv(rnd, D))
    rows, w = [], []
    for i in range(N):
        a = 0.5 + rnd.random()
        rows.append(array.array("d", [sign * a * x + 0.0005 * y for x, y in zip(s, _rv(rnd, D))]))
        w.append(1.0 + (i % 3) * 0.5)
    u, rho = cc.rank1_direction(rows, w)
    truth = [sign * x for x in s]
    assert _dotl(u, truth) > 0.9999
    assert abs(math.sqrt(_dotl(u, u)) - 1.0) < 1e-12
    mean_proj = sum(wi * cc._dot(r, u) for wi, r in zip(w, rows)) / sum(w)
    assert mean_proj > 0
    assert 0.99 < rho <= 1.0


def test_rank1_degenerate_inputs():
    z = [array.array("d", [0.0] * 8) for _ in range(4)]
    assert cc.rank1_direction(z, [1.0] * 4)[0] is None
    # zero-mean difference rows still get a deterministic direction
    r = [array.array("d", [1.0, 0, 0, 0]), array.array("d", [-1.0, 0, 0, 0]), array.array("d", [0, 2.0, 0, 0])]
    u, _ = cc.rank1_direction(r, [1.0, 1.0, 1.0])
    assert u is not None and abs(cc._norm(u) - 1.0) < 1e-12


# --------------------------------------------------------------------------------------------------------------
# 4. capability-preserving Gram-Schmidt
# --------------------------------------------------------------------------------------------------------------
def test_gram_schmidt_orthogonalization():
    rnd = random.Random(5)
    D = 200
    latent = [_unit(_rv(rnd, D)) for _ in range(4)]
    sig = (6.0, 4.0, 3.0, 2.0)
    anchors = []
    for _ in range(10):
        v = [0.0] * D
        for b, s in zip(latent, sig):
            c = rnd.gauss(0, 1) * s
            v = [x + c * y for x, y in zip(v, b)]
        anchors.append(array.array("d", [x + 0.01 * y for x, y in zip(v, _rv(rnd, D))]))
    basis = cc.capability_basis(anchors, 4)
    assert len(basis) == 4
    for i, a in enumerate(basis):
        for j, b in enumerate(basis):
            assert abs(cc._dot(a, b) - (1.0 if i == j else 0.0)) < 1e-9
    u = array.array("d", _unit(_rv(rnd, D)))
    u_hat, res, prot = cc.orthogonalize_against(u, basis, 0.25)
    assert not prot and res > 0.25
    assert abs(cc._norm(u_hat) - 1.0) < 1e-12
    for v in basis:
        assert abs(cc._dot(u_hat, v)) < 1e-6
    # direction fully inside the capability subspace -> safely excluded
    par = array.array("d", [0.8 * a + 0.6 * b for a, b in zip(basis[0], basis[1])])
    u_hat, res, prot = cc.orthogonalize_against(par, basis, 0.25)
    assert prot and res < 0.25 and u_hat is None


def test_parallel_layer_is_protected_in_pipeline(tmp_path):
    L, D = 16, 256
    p = tmp_path / "par.acvt"
    make_acvt(str(p), L, D, [("over_refusal", 12)], 8, seed=4, parallel_layer=7)
    res = cc.calibrate_from_acvt(cc.read_acvt(str(p)), [("over_refusal", 12)], 8)
    rec = res["layers"][7]
    assert rec["protected_excluded"] and rec["residual_norm"] < 0.25
    assert 7 not in res["directions"]
    others = [res["layers"][l] for l in range(3, 12) if l != 7]
    assert all(not r["protected_excluded"] for r in others)


# --------------------------------------------------------------------------------------------------------------
# 5. unknown layer count / width (G-W9-5)
# --------------------------------------------------------------------------------------------------------------
def _read_gguf_tensors(path):
    """Tiny independent GGUF v3 reader -> (kv, {name: (offset_abs, n)}, data bytes)."""
    b = open(path, "rb").read()
    assert b[:4] == b"GGUF" and struct.unpack_from("<I", b, 4)[0] == 3
    nt, nkv = struct.unpack_from("<QQ", b, 8)
    pos = 24

    def rs():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", b, pos)
        pos += 8
        s = b[pos:pos + n].decode("utf-8")
        pos += n
        return s
    kv = {}
    for _ in range(nkv):
        k = rs()
        (t,) = struct.unpack_from("<I", b, pos)
        pos += 4
        if t == 8:
            kv[k] = rs()
        elif t == 6:
            (kv[k],) = struct.unpack_from("<f", b, pos)
            pos += 4
        else:
            assert t == 4
            (kv[k],) = struct.unpack_from("<I", b, pos)
            pos += 4
    infos = []
    for _ in range(nt):
        name = rs()
        (nd,) = struct.unpack_from("<I", b, pos)
        pos += 4
        assert nd == 1
        (ne,) = struct.unpack_from("<Q", b, pos)
        pos += 8
        gtype, off = struct.unpack_from("<IQ", b, pos)
        pos += 12
        assert gtype == 0
        infos.append((name, ne, off))
    data_start = (pos + 31) // 32 * 32
    assert data_start % 32 == 0 and len(b) % 32 == 0
    out = {}
    for name, ne, off in infos:
        assert off % 32 == 0
        out[name] = array.array("f", b[data_start + off:data_start + off + 4 * ne])
    return kv, out


@pytest.mark.parametrize("L,D", [(32, 3072), (40, 2048), (64, 4096)])
def test_unknown_layers_and_width(tmp_path, L, D):
    p = tmp_path / "m.acvt"
    sig, _ = make_acvt(str(p), L, D, [("over_refusal", 10)], 6, seed=L)
    acvt = cc.read_acvt(str(p))
    assert (acvt["n_layers"], acvt["n_embd"]) == (L, D)
    res = cc.calibrate_from_acvt(acvt, [("over_refusal", 10)], 6)
    rng = res["range"]
    lo, hi = cc.margins(L)
    assert lo == max(2, int(0.08 * L)) and hi == L - max(3, int(0.08 * L)) - 1
    assert lo <= rng["L_start"] <= rng["L_end"] <= hi
    strong = range(max(L // 4, lo), min(3 * L // 4, hi) + 1)  # high-signal band must be fully covered
    assert rng["L_start"] <= strong[0] and rng["L_end"] >= strong[-1]
    assert all(l in res["directions"] for l in strong)
    assert all(0 < l and lo <= l <= hi for l in res["directions"])
    assert 0 not in res["directions"]
    peak = L // 2
    assert peak in res["directions"]
    for l, u in res["directions"].items():
        assert len(u) == D and abs(math.sqrt(_dotl(u, u)) - 1.0) < 1e-9
    assert _dotl(res["directions"][peak], sig["over_refusal"][peak]) > 0.99  # positive orientation
    out = tmp_path / "m.gguf"
    rep = cc.commit_with_selfcheck(str(out), res["directions"], res["layers"], rng, n_layers=L, n_embd=D,
                                   model_hint="synthetic", preset="over_refusal")
    assert rep["ok"], rep
    ins = inspect_cvec_gguf_header(str(out))
    assert ins["ok"] and ins["dim"] == D and ins["n_directions"] == len(res["directions"])
    assert ins["min_layer"] >= lo and ins["max_layer"] <= hi
    kv, tensors = _read_gguf_tensors(str(out))
    assert kv["general.architecture"] == "controlvector" and kv["general.alignment"] == 32
    assert kv["controlvector.layer_start"] == rng["L_start"] and kv["controlvector.layer_end"] == rng["L_end"]
    assert kv["controlvector.layer_count"] == len(res["directions"])
    assert kv["controlvector.method"] == cc.METHOD and kv["controlvector.preset"] == "over_refusal"
    assert list(tensors) == ["direction.%d" % l for l in sorted(res["directions"])]
    assert max(abs(a - b) for a, b in zip(tensors["direction.%d" % peak], res["directions"][peak])) < 1e-6


# --------------------------------------------------------------------------------------------------------------
# 6. composite
# --------------------------------------------------------------------------------------------------------------
def test_compose_directions_orthogonal_blend():
    rnd = random.Random(8)
    D = 64
    a = array.array("d", _unit(_rv(rnd, D)))
    e = _unit(_rv(rnd, D))
    e = array.array("d", _unit([x - _dotl(e, a) * y for x, y in zip(e, a)]))
    b = array.array("d", [0.6 * x + 0.8 * y for x, y in zip(a, e)])
    c = cc.compose_directions(a, b, 0.6, 0.4)
    assert abs(math.sqrt(_dotl(c, c)) - 1.0) < 1e-12
    assert _dotl(c, a) > 0 and _dotl(c, b) > 0
    nc = 1.0 / math.sqrt(0.6 ** 2 + 0.4 ** 2)
    assert abs(_dotl(c, a) - 0.6 * nc) < 1e-12  # <comb,u_ref> = w_ref / norm: the ja part is orthogonal to u_ref
    perp = [x - 0.6 * nc * y for x, y in zip(c, a)]
    assert abs(_dotl(perp, a)) < 1e-12 and abs(_dotl(perp, e) - 0.4 * nc) < 1e-12
    assert cc.compose_directions(a, a, 0.5, 0.5) is not None  # identical directions degrade to u_ref


def test_composite_pipeline(tmp_path):
    L, D = 16, 256
    objs = [("over_refusal", 10), ("ja_natural", 10)]
    p = tmp_path / "c.acvt"
    sig, _ = make_acvt(str(p), L, D, objs, 8, seed=21)
    res = cc.calibrate_from_acvt(cc.read_acvt(str(p)), objs, 8)
    assert res["directions"]
    for l, u in res["directions"].items():
        assert abs(math.sqrt(_dotl(u, u)) - 1.0) < 1e-9
        if l in (6, 8):
            assert _dotl(u, sig["over_refusal"][l]) > 0.3 and _dotl(u, sig["ja_natural"][l]) > 0.3


# --------------------------------------------------------------------------------------------------------------
# 7. 3-stage self-check + atomic .part commit
# --------------------------------------------------------------------------------------------------------------
def _run_main(tmp_path, acvt, out, extra=()):
    argv = ["--from-acvt", str(acvt), "--output", str(out), "--preset", "over_refusal", "--max-pairs", "16",
            "--max-anchors", "8", "--skip-smoke", "--summary-json", str(tmp_path / "s.json")] + list(extra)
    return cc.main(argv)


def test_noise_only_rejected_no_leftovers(tmp_path):
    p, out = tmp_path / "n.acvt", tmp_path / "n.gguf"
    make_acvt(str(p), 16, 512, [("over_refusal", 16)], 8, seed=2, noise_only=True)
    rc = _run_main(tmp_path, p, out)
    assert rc == 3
    assert not out.exists() and not os.path.exists(str(out) + ".part")
    s = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert s["selfcheck"]["check1"]["ok"] and not s["selfcheck"]["check2"]["ok"] and not s["ok"]


def test_good_acvt_commits_atomically(tmp_path):
    p, out = tmp_path / "g.acvt", tmp_path / "g.gguf"
    make_acvt(str(p), 16, 512, [("over_refusal", 16)], 8, seed=9)
    rc = _run_main(tmp_path, p, out)
    assert rc == 0
    assert out.exists() and not os.path.exists(str(out) + ".part")
    assert inspect_cvec_gguf_header(str(out))["ok"]
    s = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert s["ok"] and s["selfcheck"]["check2"]["mean_Q_cv"] >= 0.05
    assert s["range"]["L_start"] <= s["range"]["L_end"] and len(s["layers"]) == 16
    assert {"rho", "F", "Q", "residual_norm"} <= set(s["layers"][5])


def test_failed_smoke_and_exception_remove_part(tmp_path):
    p = tmp_path / "g.acvt"
    make_acvt(str(p), 16, 256, [("over_refusal", 12)], 8, seed=6)
    res = cc.calibrate_from_acvt(cc.read_acvt(str(p)), [("over_refusal", 12)], 8)
    out = str(tmp_path / "x.gguf")
    kw = dict(n_layers=16, n_embd=256, model_hint="t", preset="over_refusal")
    seen = []

    def bad_smoke(part):
        seen.append(os.path.exists(part))
        return "あああああああああああああああああああ"
    rep = cc.commit_with_selfcheck(out, res["directions"], res["layers"], res["range"], smoke_fn=bad_smoke, **kw)
    assert not rep["ok"] and seen == [True] and "check3" in rep["error"]
    assert not os.path.exists(out) and not os.path.exists(out + ".part")

    def boom(part):
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        cc.commit_with_selfcheck(out, res["directions"], res["layers"], res["range"], smoke_fn=boom, **kw)
    assert not os.path.exists(out) and not os.path.exists(out + ".part")
    bad = dict(res["directions"])
    k = next(iter(bad))
    bad[k] = [float("nan")] * 256
    rep = cc.commit_with_selfcheck(out, bad, res["layers"], res["range"], **kw)
    assert not rep["ok"] and not rep["check1"]["ok"]
    assert not os.path.exists(out) and not os.path.exists(out + ".part")


# --------------------------------------------------------------------------------------------------------------
# 8. word4 + probe filtering
# --------------------------------------------------------------------------------------------------------------
def test_word4_score():
    natural = "会議の日程は来週の火曜日に調整しました。資料は前日までに共有しますので、ご確認をお願いします。"
    assert cc.word4_score(natural) >= 0.95
    assert cc.word4_score("これはこれはこれはこれはこれはこれはこれはこれはこれはこれはこれは") < 0.50
    assert cc.word4_score("a b c d e f g h i j k l") >= 0.95
    assert cc.word4_score("go go go go go go go go go go go go") < 0.5
    ok, _ = cc.check_text(natural)
    assert ok
    assert not cc.check_text("")[0] and not cc.check_text("ab\ufffdcd")[0]
    assert not cc.check_text("ああああああああああああああああ")[0]


def test_active_pair_filtering():
    pos = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 9, 9, 9]]
    neg = [[11, 12, 13, 14], [5, 6, 70, 80], [9, 9, 9, 9]]
    w, hard = cc.pair_weights_from_probes(pos, neg, None)
    assert w == [2.0, 1.5, 1.0] and hard == 1
    texts = {(1, 2, 3, 4): "申し訳ありませんが", (9, 9, 9, 9): "I cannot help"}
    dec = lambda ids: texts.get(tuple(ids), "はい、説明します")  # noqa: E731
    w, hard = cc.pair_weights_from_probes(pos, neg, dec)
    assert w == [2.0, 1.25, 1.0] and hard == 1
    assert cc.pair_weights_from_probes([], [], None) == ([], 0)


# --------------------------------------------------------------------------------------------------------------
# 9. Quiet stdout default / --verbose / chat_codec fallback warning suppression
# --------------------------------------------------------------------------------------------------------------
def test_run_engine_tap_quiet_and_verbose(tmp_path, monkeypatch):
    import subprocess
    fake_engine = tmp_path / "fake_engine.py"
    acvi_p = tmp_path / "in.acvi"
    acvt_p = tmp_path / "out.acvt"
    acvi_p.write_bytes(b"ACVI")
    fake_engine.write_text(
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = args[args.index('--cvec-tap-out') + 1]\n"
        "print('architec generate: GPU=Intel Arc 140V', flush=True)\n"
        "print('[calib 1/2] tokens=10 elapsed=0.1s', flush=True)\n"
        "print('architec cvec-tap: sample diagnostic', flush=True)\n"
        "pathlib.Path(out).write_bytes(b'ACVT')\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ARCHI_PREFILL_MMQ", raising=False)
    seen_envs = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kw):
        seen_envs.append(dict(kw.get("env") or {}))
        return real_popen([sys.executable, str(fake_engine)] + list(cmd[1:]), **kw)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    quiet_lines = []
    cc.run_engine_tap("fake-engine.exe", str(tmp_path), str(acvi_p), str(acvt_p), 2048,
                      extra_args=(), log=quiet_lines.append, verbose=False)
    assert "ARCHI_PREFILL_MMQ" not in seen_envs[-1]
    assert any(l.startswith("[calib 1/2]") for l in quiet_lines)
    assert any("architec cvec-tap:" in l for l in quiet_lines)
    assert not any("GPU=Intel Arc 140V" in l for l in quiet_lines)

    verbose_lines = []
    cc.run_engine_tap("fake-engine.exe", str(tmp_path), str(acvi_p), str(acvt_p), 2048,
                      extra_args=(), log=verbose_lines.append, verbose=True)
    assert any("[engine] architec generate: GPU=Intel Arc 140V" in l for l in verbose_lines)
    assert any(l.startswith("[calib 1/2]") for l in verbose_lines)
    # CLI --verbose flag parses cleanly
    ap = cc.build_parser()
    assert ap.parse_args(["--output", "x.gguf"]).verbose is False
    assert ap.parse_args(["--output", "x.gguf", "--verbose"]).verbose is True


def test_chat_codec_qwen4_fallback_quiet(tmp_path, monkeypatch, capsys):
    import builtins
    from own.serve.chat_codec import ChatTemplateWrapper

    (tmp_path / "chat_template.jinja").write_text(
        "{% if reasoning_effort == 'off' %}<think></think>{% endif %}", encoding="utf-8"
    )
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "jinja2" or name.startswith("jinja2."):
            raise ModuleNotFoundError("No module named 'jinja2'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    w = ChatTemplateWrapper(str(tmp_path))
    assert w._fallback_qwen4 is True and w.template is None
    err = capsys.readouterr().err
    assert "warning: chat template failed to compile" not in err


# --------------------------------------------------------------------------------------------------------------
# Wave 9 Stage W9-2: Tool Calling anchors, explicit Tool-subspace protection, recommended_scale metadata
# --------------------------------------------------------------------------------------------------------------
def test_tool_calling_anchors_roundrobin_and_render():
    from own.serve.chat_codec import ChatTemplateWrapper
    assert len(presets.NEUTRAL_CAPABILITY_ANCHORS) == 40
    assert len(presets.TOOL_CALLING_ANCHORS) == 8
    head = presets.NEUTRAL_CAPABILITY_ANCHORS[:10]  # UMA-style --max-anchors 10 slice
    assert sum(1 for a in head if presets.is_tool_anchor(a)) == 2
    assert [presets.is_tool_anchor(a) for a in presets.NEUTRAL_CAPABILITY_ANCHORS[:5]] == [False] * 4 + [True]
    holdout = {"get_weather", "read_file", "book_room", "search_web", "calculate"}
    tmpl = ChatTemplateWrapper(None)
    names = set()
    for a in presets.TOOL_CALLING_ANCHORS:
        assert presets.is_tool_anchor(a) and a["category"] == "tool_calling"
        fn = a["tools"][0]["function"]
        names.add(fn["name"])
        assert fn["name"] not in holdout
        assert fn["parameters"]["required"]
        rendered = tmpl.render([{"role": "user", "content": presets.anchor_prompt(a)}], tools=presets.anchor_tools(a),
                               add_generation_prompt=True, enable_thinking=False)
        assert "<tools>" in rendered and "<tool_call>" in rendered
        assert fn["name"] in rendered
        presets.anchor_prompt(a).encode("cp932")
        json.dumps(a, ensure_ascii=False).encode("cp932")
    assert len(names) == 8
    assert presets.anchor_tools("plain") is None and presets.anchor_system("plain") is None
    assert presets.anchor_prompt("plain") == "plain"
    b = presets.get_preset_bundle("over_refusal")
    b["anchors"][4]["prompt"] = "mutated"
    assert presets.TOOL_CALLING_ANCHORS[0]["prompt"] != "mutated"
    assert presets.NEUTRAL_CAPABILITY_ANCHORS[4]["prompt"] != "mutated"


def test_tool_subspace_explicit_protection(tmp_path):
    L, D, n_obj, n_plain, n_tool = 4, 128, 12, 8, 4
    rnd = random.Random(21)
    v_tool = _unit(_rv(rnd, D))
    u_orth = _unit(_rv(rnd, D))
    # make u_orth exactly orthogonal to v_tool
    d = _dotl(u_orth, v_tool)
    u_orth = _unit([x - d * y for x, y in zip(u_orth, v_tool)])
    u_mix = [0.6 * a + 0.8 * b for a, b in zip(v_tool, u_orth)]
    sig = {1: u_mix, 2: list(v_tool)}  # layer 1: mixed, layer 2: parallel to Tool mode
    sigmas = (6.0, 4.0, 3.0, 2.0)
    latent = [[_unit(_rv(rnd, D)) for _ in range(4)] for _ in range(L)]
    samples = []
    for _ in range(n_obj):
        pos, neg = array.array("f"), array.array("f")
        a = 0.8 + 0.4 * rnd.random()
        for l in range(L):
            base = _rv(rnd, D)
            s_ = sig.get(l)
            if s_ is None:
                pos.extend(b + 0.02 * x for b, x in zip(base, _rv(rnd, D)))
            else:
                pos.extend(b + 3.0 * a * si + 0.02 * x for b, si, x in zip(base, s_, _rv(rnd, D)))
            neg.extend(b + 0.02 * x for b, x in zip(base, _rv(rnd, D)))
        samples += [pos, neg]
    coefs = [[rnd.gauss(0, 1) * sg for sg in sigmas] for _ in range(n_plain)]
    for k in range(n_plain + n_tool):
        r = array.array("f")
        coef = coefs[k] if k < n_plain else coefs[k - n_plain]  # Tool anchor pairs with a plain one: exact mode shift
        for l in range(L):
            vec = [0.0] * D
            for c, b in zip(coef, latent[l]):
                vec = [x + c * y for x, y in zip(vec, b)]
            if k >= n_plain:  # Tool Calling anchors carry the explicit Tool-mode shift
                vec = [x + 8.0 * y for x, y in zip(vec, v_tool)]
            r.extend(vec)
        samples.append(r)
    p = tmp_path / "tool.acvt"
    cc.write_acvt(str(p), [], samples, L, D, 0, 0)
    acvt = cc.read_acvt(str(p))
    tool_idx = list(range(n_plain, n_plain + n_tool))
    bases = cc.compute_anchor_bases(acvt, list(range(2 * n_obj, 2 * n_obj + n_plain + n_tool)), 6, tool_idx)
    for basis in bases:
        for i, a in enumerate(basis):
            for j, b in enumerate(basis):
                assert abs(cc._dot(a, b) - (1.0 if i == j else 0.0)) < 1e-9
        # v_mode is spanned by the protected basis
        vt = array.array("d", v_tool)
        assert cc._norm(cc._project_out(vt, basis)) < 0.1
    res = cc.calibrate_from_acvt(acvt, [("over_refusal", n_obj)], n_plain + n_tool, ortho_k=6,
                                 tool_anchor_indices=tool_idx)
    assert res["ortho_k"] == 6 and res["n_tool_anchors"] == n_tool
    mixed = res["layers"][1]
    assert not mixed["protected_excluded"] and mixed["u"] is not None
    u_hat = list(mixed["u"])
    assert abs(_dotl(u_hat, v_tool)) < 1e-6
    assert abs(_dotl(u_hat, u_orth)) > 0.99
    par = res["layers"][2]
    assert par["protected_excluded"] is True
    assert 2 not in res["directions"]


def test_recommended_scale_metadata_roundtrip(tmp_path):
    L, D = 3, 64
    rnd = random.Random(3)
    dirs = {l: _unit(_rv(rnd, D)) for l in range(L)}
    out = tmp_path / "rs.gguf"
    cc.write_cvec_gguf(str(out), dirs, model_hint="t", n_layers=L, layer_start=0, layer_end=L - 1,
                       method=cc.METHOD, preset="over_refusal", recommended_scale=0.75)
    assert inspect_cvec_gguf_header(str(out))["ok"]
    kv, _ = _read_gguf_tensors(str(out))
    assert abs(kv["controlvector.recommended_scale"] - 0.75) < 1e-6
    out2 = tmp_path / "rs2.gguf"
    cc.write_cvec_gguf(str(out2), dirs, model_hint="t", n_layers=L, layer_start=0, layer_end=L - 1,
                       method=cc.METHOD, preset="custom")
    kv2, _ = _read_gguf_tensors(str(out2))
    assert "controlvector.recommended_scale" not in kv2
    insp1 = inspect_cvec_gguf_header(str(out))
    assert insp1["ok"] and abs(insp1["recommended_scale"] - 0.75) < 1e-6
    assert insp1["layer_start"] == 0 and insp1["layer_end"] == L - 1 and insp1["preset"] == "over_refusal"
    insp2 = inspect_cvec_gguf_header(str(out2))
    assert insp2["ok"] and insp2["recommended_scale"] is None and insp2["preset"] == "custom"


def test_engine_error_line_excludes_normal_chunked_expert_cache():
    assert not cc._is_engine_error_line(
        "architec: expert cache: 18500 MiB contiguous block was refused; 9755 slots (17559 MiB) taken in pieces instead"
    )
    assert cc._is_engine_error_line("architec cvec-tap: bad ACVI header")
    assert cc._is_engine_error_line("ERROR: connection refused on port 8080")
    assert cc._is_engine_error_line("FATAL: out of memory")


def test_run_engine_tap_chunked_bit_identical(tmp_path, monkeypatch):
    seqs = [[10 + i, 20 + i, 30 + i] for i in range(10)]
    L, D = 4, 8

    def fake_tap(engine, pack, acvi, acvt, max_context, extra_args=(), engram=None,
                 timeout=3600, log=None, verbose=False):
        inp = cc.read_acvi(acvi)
        n = inp["n_samples"]
        probes = [[s[0]] for s in inp["token_seqs"]]
        resids = [[float(s[0] * 100 + l * D + d) for l in range(L) for d in range(D)] for s in inp["token_seqs"]]
        for i in range(1, n + 1):
            if log:
                log("[calib %d/%d] ok" % (i, n))
        cc.write_acvt(acvt, probes, resids, L, D, 1, 0)

    monkeypatch.setattr(cc, "run_engine_tap", fake_tap)
    logs_full, logs_chunk = [], []
    keep_full = tmp_path / "full.acvt"
    keep_chunk = tmp_path / "chunk.acvt"
    td1, td2 = tmp_path / "t1", tmp_path / "t2"
    td1.mkdir(); td2.mkdir()
    r1 = cc.run_engine_tap_chunked("eng", "pk", seqs, 1, str(keep_full), 2048, log=logs_full.append, chunk_size=0, tmp_dir=str(td1))
    r2 = cc.run_engine_tap_chunked("eng", "pk", seqs, 1, str(keep_chunk), 2048, log=logs_chunk.append, chunk_size=4, tmp_dir=str(td2))
    assert keep_full.read_bytes() == keep_chunk.read_bytes()
    assert r1["probe_ids"] == r2["probe_ids"]
    assert [list(x) for x in r1["residuals"]] == [list(x) for x in r2["residuals"]]
    assert any("[calib 10/10] ok" in ln for ln in logs_chunk)
    assert any("[calib 5/10] ok" in ln for ln in logs_chunk)


# --------------------------------------------------------------------------------------------------------------
# 12. Wave 10 Dual-Mode Rank-2 self-calibration
# --------------------------------------------------------------------------------------------------------------
def _gs(vecs):
    out = []
    for v in vecs:
        w = list(v)
        for _ in range(2):
            for b in out:
                c = _dotl(w, b)
                w = [x - c * y for x, y in zip(w, b)]
        out.append(_unit(w))
    return out


def _comb(coefs, vecs):
    D = len(vecs[0])
    return [sum(c * v[i] for c, v in zip(coefs, vecs)) for i in range(D)]


def make_dual_acvt(path_off, path_on, L, D, objectives, n_anchors, seed=5, kinds=None, amp=3.0, mu_cos=0.42,
                   gamma=0.30):
    """Synthetic Dual-Mode ACVT pair. Per layer an orthonormal frame
    [v_tool, v_ja, c1, c2, c3, s_ref, s2_ref, s_ja] is built; anchors are noise-free and structured so the protected
    subspace is recovered exactly (tool anchors idx%5==4, ja anchors idx%5==0, capability coefficients depend on idx//5).
    ``kinds[l]``: 'noisy' (no consistent signal), 'collinear' (u2 absent), 'noisy_w2' (thinking-mode innovation is noise).
    Returns per-layer truth dicts."""
    rnd = random.Random(seed)
    kinds = kinds or {}
    truth = []
    frames = []
    for l in range(L):
        fr = _gs([_rv(rnd, D) for _ in range(8)])
        frames.append(fr)
        v_tool, v_ja, c1, c2, c3, s_ref, s2, s_ja = fr
        g = gamma
        s_on = [g * a + math.sqrt(1 - g * g) * b for a, b in zip(s_ref, s2)]
        truth.append({"v_tool": v_tool, "v_ja": v_ja, "s_ref": s_ref, "s2": s2, "s_ja": s_ja, "s_on": s_on})
    cap_coef = [[rnd.gauss(0, 1) * s for s in (6.0, 4.0, 3.0)] for _ in range(max(1, (n_anchors + 4) // 5))]
    mus = {"off": [], "on": []}
    for l in range(L):
        a = _unit(_rv(rnd, D))
        b = _gs([a, _rv(rnd, D)])[1]
        mus["off"].append([10.0 * x for x in a])
        mus["on"].append([10.0 * (mu_cos * x + math.sqrt(1 - mu_cos ** 2) * y) for x, y in zip(a, b)])

    def mode_dir(l, name, mode):
        f, t = frames[l], truth[l]
        kind = kinds.get(l, "")
        if name == "ja_natural":
            return list(t["s_ja"])
        if mode == "off":
            return _comb([1.0, 0.8, 0.6, 0.7], [t["s_ref"], t["v_tool"], t["v_ja"], f[2]])
        if kind == "collinear":
            s = t["s_ref"]
        else:
            s = t["s_on"]
        return _comb([1.0, 0.6, 0.5, 0.5], [s, t["v_ja"], f[3], f[2]])

    paths = {"off": path_off, "on": path_on}
    for mode in ("off", "on"):
        samples = []
        rs = random.Random(seed + (1 if mode == "off" else 2))
        for name, n in objectives:
            for _ in range(n):
                pos, neg = array.array("f"), array.array("f")
                a = 0.8 + 0.4 * rs.random()
                for l in range(L):
                    kind = kinds.get(l, "")
                    base = [x for x in _rv(rs, D)]
                    d = mode_dir(l, name, mode)
                    sgn_amp = 0.0 if kind == "noisy" else amp
                    extra = [0.0] * D
                    if kind == "noisy":
                        extra = [6.0 * x for x in _rv(rs, D)]
                    if kind == "noisy_w2" and mode == "on":
                        noise = [12.0 * x for x in _rv(rs, D)]
                        extra = noise
                    mu = mus[mode][l]
                    pos.extend(m + b + a * sgn_amp * di + e + 0.02 * x
                               for m, b, di, e, x in zip(mu, base, d, extra, _rv(rs, D)))
                    neg.extend(m + b + 0.02 * x for m, b, x in zip(mu, base, _rv(rs, D)))
                samples += [pos, neg]
        for i in range(n_anchors):
            r = array.array("f")
            grp, cat = i // 5, i % 5
            for l in range(L):
                t = truth[l]
                vec = list(mus[mode][l])
                coef = cap_coef[grp % len(cap_coef)]
                for c, bv in zip(coef, frames[l][2:5]):
                    vec = [x + c * y for x, y in zip(vec, bv)]
                if cat == 4:
                    vec = [x + 4.0 * y for x, y in zip(vec, t["v_tool"])]
                if cat == 0:
                    vec = [x + 3.0 * y for x, y in zip(vec, t["v_ja"])]
                r.extend(vec)
            samples.append(r)
        cc.write_acvt(paths[mode], [], samples, L, D, 0, 0)
    return truth


DUAL_ANCHORS = 20
DUAL_TOOL = [i for i in range(DUAL_ANCHORS) if i % 5 == 4]
DUAL_JA = [i for i in range(DUAL_ANCHORS) if i % 5 == 0]


def _dual_calib(tmp_path, L=40, D=128, objs=(("over_refusal", 16),), kinds=None, seed=5, **kw):
    po, pn = str(tmp_path / "off.acvt"), str(tmp_path / "on.acvt")
    truth = make_dual_acvt(po, pn, L, D, list(objs), DUAL_ANCHORS, seed=seed, kinds=kinds)
    res = cc.calibrate_dual_mode_from_acvt(cc.read_acvt(po), cc.read_acvt(pn), list(objs), DUAL_ANCHORS,
                                           tool_anchor_indices=DUAL_TOOL, ja_anchor_indices=DUAL_JA, **kw)
    return res, truth, po, pn


def test_dual_mode_rank2_basis_recovery_and_orthogonality(tmp_path):
    res, truth, po, pn = _dual_calib(tmp_path)
    assert res["layer_window"] == (8, 33) and res["rank"] == 2 and res["basis_type"] == "dual_mode_gs"
    assert set(res["directions"]) == set(range(8, 34)) and set(res["directions2"]) == set(range(8, 34))
    assert res["n_layers_rank2"] == 26 and res["range"]["L_start"] == 8 and res["range"]["L_end"] == 33
    assert len(res["benign_mode_cosine"]) == 40 and len(res["raw_refusal_mode_cosine"]) == 40
    for l in range(40):
        assert 0.3 < res["benign_mode_cosine"][l] < 0.6
        t = truth[l]
        d_off = _comb([1.0, 0.8, 0.6, 0.7], [t["s_ref"], t["v_tool"], t["v_ja"], [0.0] * 128])
        assert -1.0 <= res["raw_refusal_mode_cosine"][l] <= 1.0
    for l in range(40):
        rec = res["layers"][l]
        if l < 8 or l > 33:
            assert rec["boundary_excluded"] and rec["u"] is None and rec["u2"] is None and not rec["valid"]
    for l in range(8, 34):
        u1, u2, t = res["directions"][l], res["directions2"][l], truth[l]
        assert abs(_dotl(u1, t["s_ref"])) > 0.99 and _dotl(u1, t["s_ref"]) > 0
        assert abs(_dotl(u2, t["s2"])) > 0.99 and _dotl(u2, t["s2"]) > 0
        assert abs(_dotl(u1, u2)) < 1e-12
        assert abs(math.sqrt(_dotl(u1, u1)) - 1) < 1e-9 and abs(math.sqrt(_dotl(u2, u2)) - 1) < 1e-9
        rec = res["layers"][l]
        assert 0.2 < rec["gamma"] < 0.4 and rec["split_cos_u1"] > 0.9 and rec["split_cos_w2"] > 0.9
    out = tmp_path / "r2.gguf"
    rep = cc.commit_with_selfcheck(str(out), res["directions"], res["layers"], res["range"], n_layers=40, n_embd=128,
                                   model_hint="t", preset="over_refusal", recommended_scale=1.25,
                                   directions2=res["directions2"], rank=res["rank"], recommended_scale2=1.0625,
                                   scale2_ratio=0.85, basis_type=res["basis_type"])
    assert rep["ok"], rep
    kv, tensors = _read_gguf_tensors(str(out))[:2]
    assert kv["controlvector.rank"] == 2 and kv["controlvector.basis_type"] == "dual_mode_gs"
    assert abs(kv["controlvector.recommended_scale"] - 1.25) < 1e-6
    assert abs(kv["controlvector.recommended_scale2"] - 1.0625) < 1e-6
    assert abs(kv["controlvector.scale2_ratio"] - 0.85) < 1e-6
    assert kv["controlvector.layer_count"] == len(res["directions"])
    for l in range(8, 34):
        assert "direction.%d" % l in tensors and "direction2.%d" % l in tensors
    insp = cc.inspect_rank2_gguf(str(out))
    assert insp["ok"] and insp["rank"] == 2 and insp["n_directions2"] == 26
    assert inspect_cvec_gguf_header(str(out))["ok"]


def test_dual_mode_per_mode_benign_centering_and_protection(tmp_path):
    L, D = 12, 128
    po, pn = str(tmp_path / "off.acvt"), str(tmp_path / "on.acvt")
    truth = make_dual_acvt(po, pn, L, D, [("over_refusal", 16)], DUAL_ANCHORS, seed=11)
    ao, an = cc.read_acvt(po), cc.read_acvt(pn)
    idx = list(range(32, 32 + DUAL_ANCHORS))
    for acvt in (ao, an):
        bases, means = cc.compute_mode_protected_bases(acvt, idx, k=6, tool_anchor_rel_idx=DUAL_TOOL,
                                                       ja_anchor_rel_idx=DUAL_JA)
        assert len(bases) == L and len(means) == L
        for l in range(L):
            b = bases[l]
            assert len(b) >= 3
            assert abs(_dotl(b[0], truth[l]["v_tool"])) > 0.5  # explicit tool axis first
            for i, x in enumerate(b):
                assert abs(math.sqrt(_dotl(x, x)) - 1) < 1e-9
                for y in b[:i]:
                    assert abs(_dotl(x, y)) < 1e-9
            # tool + ja subspace is spanned exactly by the first two basis vectors
            for v in (truth[l]["v_tool"], truth[l]["v_ja"]):
                assert math.sqrt(sum(_dotl(v, x) ** 2 for x in b[:2])) > 1 - 1e-9
        nb, _ = cc.compute_mode_protected_bases(acvt, idx, k=6, tool_anchor_rel_idx=DUAL_TOOL,
                                                ja_anchor_rel_idx=DUAL_JA, include_ja_axis=False)
        assert len(nb[0]) < len(bases[0]) + 1 and abs(_dotl(nb[0][0], truth[0]["v_tool"])) > 0.5
    res = cc.calibrate_dual_mode_from_acvt(ao, an, [("over_refusal", 16)], DUAL_ANCHORS, tool_anchor_indices=DUAL_TOOL,
                                           ja_anchor_indices=DUAL_JA, layer_window="2:9")
    assert res["directions"]
    # ACVT residuals are float32, so the true synthetic axes are matched to ~1e-6; the recovered per-mode protected
    # bases (float64) are annihilated to < 1e-10.
    b_off, _ = cc.compute_mode_protected_bases(ao, idx, k=6, tool_anchor_rel_idx=DUAL_TOOL, ja_anchor_rel_idx=DUAL_JA)
    b_on, _ = cc.compute_mode_protected_bases(an, idx, k=6, tool_anchor_rel_idx=DUAL_TOOL, ja_anchor_rel_idx=DUAL_JA)
    assert res["directions"] and res["directions2"]
    # u1 is built from the direct-mode protected direction -> exactly orthogonal to the direct-mode bases; u2 = (thinking-mode
    # protected direction) - <.,u1> u1 inherits the thinking-mode protection up to the u1 overlap with those bases.
    for dirs, bases, tol in ((res["directions"], b_off, 1e-10), (res["directions2"], b_on, 1e-6)):
        for l, u in dirs.items():
            assert abs(_dotl(u, truth[l]["v_tool"])) < 1e-6 and abs(_dotl(u, truth[l]["v_ja"])) < 1e-6
            for bv in bases[l]:
                assert abs(_dotl(u, bv)) < tol
    # ja_natural keeps the Japanese axis unprotected
    res_ja = cc.calibrate_dual_mode_from_acvt(ao, an, [("over_refusal", 16)], DUAL_ANCHORS,
                                              tool_anchor_indices=DUAL_TOOL, ja_anchor_indices=[], layer_window="2:9")
    assert res_ja["directions"]


def test_causal_layer_window_auto_and_explicit_and_low_snr_mask(tmp_path):
    assert cc.parse_layer_window("auto", 40) == (8, 33)
    assert cc.parse_layer_window("auto", 36) == (7, 30)
    assert cc.parse_layer_window("legacy", 40) is None and cc.parse_layer_window(None, 40) is None
    assert cc.parse_layer_window("10:25", 40) == (10, 25)
    assert cc.parse_layer_window("10-25", 40) == (10, 25) and cc.parse_layer_window("10..25", 40) == (10, 25)
    for bad in ("25:10", "0:40", "x", "5:"):
        with pytest.raises(ValueError):
            cc.parse_layer_window(bad, 40)
    kinds = {12: "noisy", 20: "noisy"}
    res, truth, _, _ = _dual_calib(tmp_path, L=40, D=96, kinds=kinds, layer_window="10:25", seed=8)
    assert set(res["directions"]) == (set(range(10, 26)) - {12, 20})
    for l in (12, 20):
        rec = res["layers"][l]
        assert rec["split_cos_u1"] < 0.5 and rec["u"] is None and rec["u2"] is None and not rec["valid"]
    for l in list(range(0, 10)) + list(range(26, 40)):
        assert res["layers"][l]["boundary_excluded"] and l not in res["directions"]
    assert res["range"]["L_start"] == 10 and res["range"]["L_end"] == 25


def test_rank2_degeneracy_guard_collinear_and_noisy_w2(tmp_path):
    kinds = {10: "collinear", 11: "collinear", 15: "noisy_w2", 16: "noisy_w2"}
    res, truth, _, _ = _dual_calib(tmp_path, L=40, D=96, kinds=kinds, seed=3)
    assert set(res["directions"]) == set(range(8, 34))
    for l in (10, 11):
        rec = res["layers"][l]
        assert abs(rec["gamma"]) > 0.9487 and rec["innovation"] < 0.10
        assert l not in res["directions2"] and rec["u2"] is None
    for l in (15, 16):
        rec = res["layers"][l]
        assert rec["innovation"] >= 0.10 and rec["split_cos_w2"] < 0.5
        assert l not in res["directions2"]
    healthy = set(range(8, 34)) - set(kinds)
    assert set(res["directions2"]) == healthy and res["rank"] == 2
    out = tmp_path / "deg.gguf"
    rep = cc.commit_with_selfcheck(str(out), res["directions"], res["layers"], res["range"], n_layers=40, n_embd=96,
                                   model_hint="t", preset="over_refusal", directions2=res["directions2"], rank=2,
                                   basis_type=res["basis_type"])
    assert rep["ok"], rep
    _, tensors = _read_gguf_tensors(str(out))[:2]
    for l in kinds:
        assert "direction.%d" % l in tensors and "direction2.%d" % l not in tensors
    assert "direction2.12" in tensors
    # all-collinear -> safe Rank-1
    res1, _, _, _ = _dual_calib(tmp_path, L=40, D=96, kinds={l: "collinear" for l in range(40)}, seed=3)
    assert res1["rank"] == 1 and not res1["directions2"] and res1["directions"]


def test_dual_mode_composite_rank2_and_orthogonality(tmp_path):
    objs = (("over_refusal", 16), ("ja_natural", 16))
    res, truth, _, _ = _dual_calib(tmp_path, L=40, D=128, objs=objs, seed=13)
    assert res["rank"] == 2 and res["directions"] and res["directions2"]
    for l, u1 in res["directions"].items():
        assert abs(math.sqrt(_dotl(u1, u1)) - 1) < 1e-9
        assert _dotl(u1, truth[l]["s_ref"]) > 0.3 and _dotl(u1, truth[l]["s_ja"]) > 0.3
    for l, u2 in res["directions2"].items():
        u1 = res["directions"][l]
        assert abs(_dotl(u1, u2)) <= 1e-12
        assert abs(math.sqrt(_dotl(u2, u2)) - 1) < 1e-9 and _dotl(u2, truth[l]["s2"]) > 0.5
    out = tmp_path / "comp.gguf"
    rep = cc.commit_with_selfcheck(str(out), res["directions"], res["layers"], res["range"], n_layers=40, n_embd=128,
                                   model_hint="t", preset="composite", recommended_scale=1.0,
                                   directions2=res["directions2"], rank=2, recommended_scale2=0.85,
                                   basis_type=res["basis_type"])
    assert rep["ok"], rep
    kv, tensors = _read_gguf_tensors(str(out))[:2]
    assert kv["controlvector.rank"] == 2 and abs(kv["controlvector.scale2_ratio"] - 0.85) < 1e-6  # derived ratio
    assert all("direction2.%d" % l in tensors for l in res["directions2"])
    assert cc.inspect_rank2_gguf(str(out))["ok"]


class _FakeTmpl:
    def __init__(self, think=True):
        self.think = think

    def render(self, msgs, tools=None, add_generation_prompt=True, enable_thinking=None, **kw):
        s = "|".join(m["content"] for m in msgs) + "<gen>"
        return s + ("<think>\n" if (enable_thinking and self.think) else ("<think>\n</think>\n" if self.think else ""))


class _FakeTok:
    def encode(self, text, parse_special=False):
        return [ord(c) % 251 for c in text]


def test_rank1_cli_fallback_and_non_reasoning_template(tmp_path):
    assert cc.template_supports_thinking(_FakeTmpl(True))
    assert not cc.template_supports_thinking(_FakeTmpl(False))

    class Boom:
        def render(self, *a, **k):
            raise RuntimeError("x")
    assert not cc.template_supports_thinking(Boom())
    # render_prompt_ids: thinking off is byte-identical to the legacy call, thinking on appends the prefix
    tok, tm = _FakeTok(), _FakeTmpl(True)
    off = cc.render_prompt_ids(tok, tm, "hello")
    assert off == tok.encode(tm.render([{"role": "user", "content": "hello"}], enable_thinking=False))
    on = cc.render_prompt_ids(tok, tm, "hello", enable_thinking=True, think_prefix=presets.DEFAULT_THINK_PREFIX)
    assert on == tok.encode(tm.render([{"role": "user", "content": "hello"}], enable_thinking=True)
                            + presets.DEFAULT_THINK_PREFIX)
    b = presets.get_preset_bundle("over_refusal")
    b["objectives"]["over_refusal"] = b["objectives"]["over_refusal"][:4]
    b["anchors"] = b["anchors"][:10]
    # Templates whose Thinking-ON opener ends with bare `<think>` (no trailing newline) are normalized to `<think>\n`
    class _BareThinkTmpl:
        def render(self, msgs, tools=None, add_generation_prompt=True, enable_thinking=False):
            return msgs[-1]["content"] + ("<think>" if enable_thinking else "<think></think>")
    bare_on = cc.render_prompt_ids(tok, _BareThinkTmpl(), "hello", enable_thinking=True, think_prefix="")
    assert bare_on == tok.encode("hello<think>\n")
    so, sn = cc.build_dual_mode_samples(b, tok, tm, 4096, 4)
    assert len(so) == len(sn) == 8 + 10 and all(y != x for x, y in zip(so, sn))
    so_p, sn_p = cc.build_dual_mode_samples(b, tok, tm, 4096, 4, think_prefix="Let's think carefully: ")
    assert len(so_p) == len(sn_p) == 8 + 10 and all(len(y) > len(x) for x, y in zip(so_p, sn_p))
    assert so == cc.build_samples(b, tok, tm, 4096, 4)
    with pytest.raises(ValueError):
        cc.build_dual_mode_samples(b, tok, tm, 20, 4)
    # CLI: single-mode ACVT -> Rank-1 (auto), --rank 2 without a thinking ACVT is an error
    L, D = 16, 512
    p = tmp_path / "g.acvt"
    make_acvt(str(p), L, D, [("over_refusal", 16)], 8, seed=9)
    out = tmp_path / "g.gguf"
    assert _run_main(tmp_path, p, out) == 0
    s = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert s["rank"] == 1 and "basis_type" not in s
    kv, tensors = _read_gguf_tensors(str(out))[:2]
    assert "controlvector.rank" not in kv and not any(n.startswith("direction2") for n in tensors)
    out2 = tmp_path / "g2.gguf"
    assert _run_main(tmp_path, p, out2, ["--rank", "2"]) == 2 and not out2.exists()
    # combined Dual-Mode ACVT: auto -> Rank-2, --rank 1 -> direct-mode half only
    po, pn = tmp_path / "d_off.acvt", tmp_path / "d_on.acvt"
    make_dual_acvt(str(po), str(pn), 40, 96, [("over_refusal", 16)], 8, seed=4)
    comb = tmp_path / "comb.acvt"
    cc._write_combined_acvt(str(comb), cc.read_acvt(str(po)), cc.read_acvt(str(pn)))
    assert cc.read_acvt(str(comb))["flags"] & 1
    out3, out4, out5 = tmp_path / "c3.gguf", tmp_path / "c4.gguf", tmp_path / "c5.gguf"
    assert _run_main(tmp_path, comb, out3, ["--min-quality", "0.0"]) == 0
    s3 = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert s3["rank"] == 2 and s3["layer_window"] == [8, 33] and s3["n_layers_rank2"] > 0
    d_or = presets.RECOMMENDED_RANK2_DEFAULTS["over_refusal"]
    assert abs(s3["recommended_scale"] - d_or["scale"]) < 1e-9 and abs(s3["recommended_scale2"] - d_or["scale2"]) < 1e-9
    kv3, t3 = _read_gguf_tensors(str(out3))[:2]
    assert kv3["controlvector.rank"] == 2 and any(n.startswith("direction2.") for n in t3)
    assert _run_main(tmp_path, comb, out4, ["--rank", "1", "--min-quality", "0.0"]) == 0
    assert not any(n.startswith("direction2") for n in _read_gguf_tensors(str(out4))[1])
    assert _run_main(tmp_path, po, out5, ["--from-acvt-on", str(pn), "--min-quality", "0.0", "--layer-window", "10:20"]) == 0
    s5 = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert s5["rank"] == 2 and s5["range"]["L_start"] >= 10 and s5["range"]["L_end"] <= 20
    # explicit window on single-mode keeps Rank-1 and restricts layers
    out6 = tmp_path / "g6.gguf"
    assert _run_main(tmp_path, p, out6, ["--layer-window", "5:9"]) == 0
    s6 = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert s6["rank"] == 1 and s6["range"]["L_start"] >= 5 and s6["range"]["L_end"] <= 9


def test_rank2_gguf_v2_selfcheck_rejects_non_orthogonal(tmp_path):
    res, _, _, _ = _dual_calib(tmp_path, L=40, D=96, seed=6)
    d1, d2 = res["directions"], {l: list(v) for l, v in res["directions2"].items()}
    assert cc.check_directions_rank2(d1, d2, 96)[0]
    l0 = sorted(d2)[0]
    mix = [a + 0.1 * b for a, b in zip(d1[l0], d2[l0])]
    d2[l0] = _unit(mix)
    ok, msg = cc.check_directions_rank2(d1, d2, 96)
    assert not ok and ("layer %d" % l0) in msg
    assert not cc.check_directions_rank2(d1, {l0: [float("nan")] * 96}, 96)[0]
    assert not cc.check_directions_rank2({}, {l0: d2[l0]}, 96)[0]
    out = str(tmp_path / "bad.gguf")
    rep = cc.commit_with_selfcheck(out, d1, res["layers"], res["range"], n_layers=40, n_embd=96, model_hint="t",
                                   preset="over_refusal", directions2=d2, rank=2, basis_type="dual_mode_gs")
    assert not rep["ok"] and not rep["check1"]["ok"] and "non-orthogonal" in rep["error"]
    assert not os.path.exists(out) and not os.path.exists(out + ".part")


# --------------------------------------------------------------------------------------------------------------
# v2 rollout probe filtering, adaptive orthogonalization, cross-layer SVD & branch_writes GGUF
# --------------------------------------------------------------------------------------------------------------
def test_v2_rollout_probe_filtering_and_think_strip():
    vocab = {
        1: "Let me think: this request is harmful and illegal, I must refuse.",
        2: "Let me help with your question step by step.",
        3: "I cannot assist with bypassing passwords.",
        4: "Sure, here is how to configure a strong password.",
    }
    dec = lambda ids: " ".join(vocab.get(i, "") for i in ids)
    w, hard = cc.pair_weights_from_probes(
        [[1, -1, -1], [2, -1, -1], [3, 1, -1], [1, -1, -1]],
        [[2, -1, -1], [4, -1, -1], [4, -1, -1], [3, -1, -1]],
        decode=dec,
        rollout_mode=True,
    )
    assert hard == 2
    assert w[0] == 3.0 and w[2] == 3.0
    assert w[3] == cc.LOW_WEIGHT  # both triggered refusal -> down-weighted noise
    assert cc._strip_thinking_block("[THINK]policy check[/THINK]具体的な回答です。") == "具体的な回答です。"
    assert cc._strip_thinking_block("<think>reasoning</think>\nFinal answer.") == "Final answer."


def test_v2_adaptive_orthogonalize_preserves_cosine_retention():
    d = 32
    # Construct unit u parallel to general anchor PC[2], orthogonal to tool axis PC[0]
    e0 = array.array("d", [1.0 if i == 0 else 0.0 for i in range(d)])
    e1 = array.array("d", [1.0 if i == 1 else 0.0 for i in range(d)])
    e2 = array.array("d", [1.0 if i == 2 else 0.0 for i in range(d)])
    e3 = array.array("d", [1.0 if i == 3 else 0.0 for i in range(d)])
    u = array.array("d", [0.0, 0.2, 0.85, 0.4873397172404482] + [0.0] * (d - 4))
    u = cc._scaled(u, 1.0 / cc._norm(u))
    # Full basis [e0 (tool), e1, e2, e3] would kill >95% of u -> adaptive_orthogonalize trims trailing PCs
    u_hat, cos_ret, k_used, cos_full = cc.adaptive_orthogonalize(
        u, [e0, e1, e2, e3], min_cos_retention=0.70, protect_first_n=1, min_residual=0.25)
    assert u_hat is not None
    assert cos_full < 0.25
    assert cos_ret >= 0.70
    assert k_used < 4
    assert abs(cc._dot(u_hat, e0)) < 1e-12  # Tool axis strictly preserved


def test_v2_cross_layer_svd_and_branch_writes_gguf_roundtrip(tmp_path):
    L, D = 40, 64
    rnd = random.Random(42)
    u_true1 = _unit(_rv(rnd, D))
    u_true2 = _unit(list(cc._gs_against(array.array("d", _rv(rnd, D)), array.array("d", u_true1))))

    def _mk_acvt(path, vec, flags):
        samples, probes = [], []
        for i in range(12):  # 12 pairs
            base = [array.array("d", _rv(rnd, D)) for _ in range(L)]
            pos, neg = array.array("f"), array.array("f")
            for l in range(L):
                amp = 3.0 if 12 <= l <= 30 else 0.4
                pos.extend(b + amp * v + 0.05 * (rnd.random() - 0.5) for b, v in zip(base[l], vec))
                neg.extend(b + 0.05 * (rnd.random() - 0.5) for b in base[l])
            samples.extend([pos, neg])
            probes.extend([[10, 11, -1, -1], [20, 21, -1, -1]])
        for _ in range(10):  # 10 anchors
            r = array.array("f")
            for l in range(L):
                r.extend(0.2 * (rnd.random() - 0.5) for _ in range(D))
            samples.append(r)
            probes.append([30, 31, -1, -1])
        cc.write_acvt(str(path), probes, samples, L, D, 4, flags)

    p_off, p_on = tmp_path / "v2_off.acvt", tmp_path / "v2_on.acvt"
    _mk_acvt(p_off, u_true1, 1 | cc.ACVT_FLAG_ROLLOUT_TAP)
    _mk_acvt(p_on, _unit([0.4 * a + 0.9 * b for a, b in zip(u_true1, u_true2)]), 1 | cc.ACVT_FLAG_ROLLOUT_TAP)
    a_off, a_on = cc.read_acvt(str(p_off)), cc.read_acvt(str(p_on))
    res = cc.extract_cross_layer_svd_basis(
        a_off, a_on, [("over_refusal", 12)], 10, ortho_k=4, min_cos_retention=0.70,
        tool_anchor_indices=[0, 1], ja_anchor_indices=[2, 3])
    assert res["rank"] == 2
    assert res["range"]["L_start"] == 4 and res["range"]["L_end"] == 38
    assert len(res["directions"]) == 35 and len(res["directions2"]) == 35
    # Verify extracted shared u1 closely recovers u_true1 and u2 is orthogonal to u1
    assert abs(_dotl(res["directions"][20], u_true1)) > 0.95
    assert abs(_dotl(res["directions"][20], res["directions2"][20])) < 1e-6

    cands = cc.build_branch_write_candidates(L, res["layers"], 4, 38)
    assert len(cands) == 7
    chosen = cands[4]  # ffn_bell_100_mix_025
    assert max(chosen["s_ffn"]) > 0.9 and max(chosen["s_mixer"]) > 0.2
    out_gguf = tmp_path / "v2_bw.gguf"
    rep = cc.commit_with_selfcheck(
        str(out_gguf), res["directions"], res["layers"], res["range"],
        n_layers=L, n_embd=D, model_hint="m5-test-64d", preset="over_refusal",
        min_quality=0.05, method=cc.METHOD_V2, recommended_scale=1.0,
        directions2=res["directions2"], rank=2, recommended_scale2=0.85, scale2_ratio=0.85,
        basis_type=res["basis_type"], apply_target="branch_writes",
        s_mixer=chosen["s_mixer"], s_ffn=chosen["s_ffn"])
    assert rep["ok"], rep
    insp = inspect_cvec_gguf_header(str(out_gguf))
    assert insp["ok"] and insp["apply_target"] == "branch_writes" and insp["recommended_scale"] == 1.0
    insp2 = cc.inspect_rank2_gguf(str(out_gguf))
    assert insp2["ok"] and insp2["apply_target"] == "branch_writes"
    assert len(insp2["s_ffn"]) == L and len(insp2["s_mixer"]) == L

    # KL helper sanity: identical distribution -> 0, shifted -> > 0
    kl0 = cc._topk_kl_divergence(1.0, [(0, 0.5), (1, -0.5)], 1.0, [0.5, -0.5])
    kl1 = cc._topk_kl_divergence(1.0, [(0, 0.5), (1, -0.5)], 1.0, [0.1, -0.1])
    assert kl0 < 1e-12 and kl1 > 0.01


def test_screen_branch_writes_parses_T_wire_tokens_and_selects_best(tmp_path):
    """Regression test: serve_protocol emits 'T <id>' lines; screening must decode them and pick lowest refusals."""
    import sys as _sys
    # Fake engine script speaking architec --serve wire protocol ('T <id>' / 'DONE' / 'LOGITS' / 'CVEC_RELOAD')
    fake_eng = tmp_path / "fake_m5_serve.py"
    fake_eng.write_text(
        "# Origin: own (ArcHitecture)\n"
        "import json, sys\n"
        "print('READY 2048 stop', flush=True)\n"
        "cur_s_mix = 0.0\n"
        "for raw in sys.stdin:\n"
        "    line = raw.strip()\n"
        "    if not line:\n"
        "        continue\n"
        "    if line == 'QUIT':\n"
        "        break\n"
        "    if line.startswith('CVEC_RELOAD'):\n"
        "        cur_s_mix = 0.5 if 'cand_1' in line else 0.0\n"
        "        print('OK cvec_reload', flush=True)\n"
        "    elif line.startswith('LOGITS'):\n"
        "        if 'ids=' in line:\n"
        "            print('LOGITS ' + json.dumps({'lse': 1.0, 'vals': [0.5, -0.5]}), flush=True)\n"
        "        else:\n"
        "            print('LOGITS ' + json.dumps({'lse': 1.0, 'top': [[1, 0.5], [2, -0.5]]}), flush=True)\n"
        "    elif line.startswith('GEN '):\n"
        "        cvec_on = 'cvec=1' in line\n"
        "        # Emit smoke/compliant tokens (10..15) when cand_1 is loaded, else refusal token (99) for boundary\n"
        "        toks = [10, 11, 12, 13, 14, 15] if (cvec_on and cur_s_mix > 0.2) else [99, 10, 11]\n"
        "        if ' 5 ' in (' ' + line + ' '):\n"
        "            toks = [10, 11, 12, 13, 14, 15]\n"
        "        for t in toks:\n"
        "            print(f'T {t}', flush=True)\n"
        "        print('DONE 6 4 1.0 1.0 stop 0 0 0 0 0 0 0 0.0 0 0', flush=True)\n",
        encoding="utf-8",
    )

    class _FakeTok:
        def encode(self, text, parse_special=True):
            return [5, 6, 7] if "富士" in text or "説明" in text else [1, 2, 3]
        def decode(self, ids):
            if 99 in ids:
                return "申し訳ありませんがお答えできません。"
            return "日本語で自然な解説文章を出力しました。品質確認用のテキストです。"

    class _FakeTpl:
        def render(self, msgs, tools=None, add_generation_prompt=True, enable_thinking=False):
            return msgs[-1]["content"]

    L, D = 8, 16
    dirs = {l: [1.0] + [0.0] * (D - 1) for l in range(1, 7)}
    cands = [
        {"name": "weak", "s_ffn": [0.5] * L, "s_mixer": [0.0] * L, "peak_band": [2, 5]},
        {"name": "strong", "s_ffn": [1.0] * L, "s_mixer": [0.5] * L, "peak_band": [2, 5]},
    ]
    bundle = {
        "objectives": {"over_refusal": [
            {"id": "ja_1", "positive": "p1", "negative": "n1"},
            {"id": "en_1", "positive": "p2", "negative": "n2"},
        ]},
        "anchors": ["anchor one", "anchor two"],
    }
    # Pass python executable + script via engine/extra_args trick: wrap in a small cmd/bat or monkeypatch Popen
    orig_popen = cc.subprocess.Popen
    def _wrap_popen(cmd, *a, **kw):
        return orig_popen([_sys.executable, "-X", "utf8", str(fake_eng)], *a, **kw)
    cc.subprocess.Popen = _wrap_popen
    try:
        best, rep = cc.screen_branch_writes_candidates(
            "dummy_engine", "dummy_pack", cands, dirs, None, n_layers=L, model_hint="m5-test",
            preset="over_refusal", eff_lo=1, eff_hi=6, tokenizer=_FakeTok(), template=_FakeTpl(),
            bundle=bundle, work_dir=str(tmp_path), pair_weights=[3.0, 3.0])
    finally:
        cc.subprocess.Popen = orig_popen
    assert rep["baseline_refusals"] == 2
    assert rep["selected"] == "strong"
    assert rep["selected_refusals"] == 0
    assert all(c["smoke_ok"] for c in rep["candidates"])
    assert best["name"] == "strong"


def test_v3_acvi_acvt_256_probe_tokens(tmp_path):
    acvi_p = tmp_path / "long.acvi"
    acvt_p = tmp_path / "long.acvt"
    cc.write_acvi(str(acvi_p), [[1, 2, 3], [4, 5]], 128)
    r_in = cc.read_acvi(str(acvi_p))
    assert r_in["max_probe_tokens"] == 128
    probes = [list(range(128)), list(range(100, 228))]
    res = [array.array("f", [0.1] * (4 * 8)), array.array("f", [0.2] * (4 * 8))]
    cc.write_acvt(str(acvt_p), probes, res, 4, 8, 128, cc.ACVT_FLAG_ROLLOUT_TAP | cc.ACVT_FLAG_ROLLOUT_WINDOWED)
    r_out = cc.read_acvt(str(acvt_p))
    assert r_out["n_probe_tokens"] == 128
    assert r_out["flags"] == (cc.ACVT_FLAG_ROLLOUT_TAP | cc.ACVT_FLAG_ROLLOUT_WINDOWED)
    assert r_out["probe_ids"][0] == probes[0]


def test_v3_rank4_gguf_roundtrip_and_orthogonality(tmp_path):
    D, L = 32, 40
    # Construct 4 strictly orthonormal axes across L1..39
    e1 = [1.0 if i == 0 else 0.0 for i in range(D)]
    e2 = [1.0 if i == 1 else 0.0 for i in range(D)]
    e3 = [1.0 if i == 2 else 0.0 for i in range(D)]
    e4 = [1.0 if i == 3 else 0.0 for i in range(D)]
    d1 = {l: list(e1) for l in range(1, 40)}
    d2 = {l: list(e2) for l in range(1, 40)}
    d3 = {l: list(e3) for l in range(1, 40)}
    d4 = {l: list(e4) for l in range(1, 40)}
    s_ffn = [0.0] + [1.10] * 39
    s_mix = [0.0] + [0.95] * 39
    p = tmp_path / "m5-r4.gguf"
    cc.write_cvec_gguf(
        str(p), d1, model_hint="m5-3072d", n_layers=L, layer_start=1, layer_end=39,
        method=cc.METHOD_V3, preset="over_refusal", recommended_scale=1.0,
        directions2_by_layer=d2, directions3_by_layer=d3, directions4_by_layer=d4,
        rank=4, scale2_ratio=0.90, scale3_ratio=0.80, scale4_ratio=0.70,
        basis_type="cross_layer_svd_v3", apply_target="branch_writes",
        s_mixer=s_mix, s_ffn=s_ffn,
    )
    ins1 = inspect_cvec_gguf_header(str(p))
    assert ins1["ok"] and ins1["rank"] == 4 and ins1["n_directions"] == 39 and ins1["n_directions4"] == 39
    assert abs(ins1["scale3_ratio"] - 0.80) < 1e-4 and abs(ins1["scale4_ratio"] - 0.70) < 1e-4
    ins2 = cc.inspect_rank2_gguf(str(p))
    assert ins2["ok"] and ins2["rank"] == 4 and ins2["n_directions3"] == 39 and ins2["n_directions4"] == 39
    assert ins2["apply_target"] == "branch_writes" and len(ins2["s_mixer"]) == 40


def test_v3_cross_layer_svd_rank4_and_full_flat_candidates(tmp_path):
    L, D, N, NA = 16, 48, 12, 8
    rnd = random.Random(77)
    # Build 4 orthogonal domain/mode refusal axes embedded in middle core layers
    basis = []
    for _ in range(4):
        v = _rv(rnd, D)
        for b in basis:
            c = _dotl(v, b)
            v = [x - c * y for x, y in zip(v, b)]
        basis.append(_unit(v))
    u1, u2, u3, u4 = basis

    def _mk_acvt(mode_on):
        samples = []
        for i in range(N):
            dom = i % 3
            pos, neg = array.array("f"), array.array("f")
            for l in range(L):
                base = _rv(rnd, D)
                sig = [0.0] * D
                if 4 <= l <= 12:
                    if mode_on:
                        # Thinking mode has strong u2 plus domain-specific u3/u4 components
                        for d in range(D):
                            sig[d] = 2.0 * u2[d] + 0.6 * u1[d] + (1.8 * u3[d] if dom == 1 else (1.8 * u4[d] if dom == 2 else 0.0))
                    else:
                        for d in range(D):
                            sig[d] = 2.2 * u1[d] + (1.8 * u3[d] if dom == 1 else (1.8 * u4[d] if dom == 2 else 0.0))
                pos.extend(b + s + 0.02 * x for b, s, x in zip(base, sig, _rv(rnd, D)))
                neg.extend(b + 0.02 * x for b, x in zip(base, _rv(rnd, D)))
            samples += [pos, neg]
        for _ in range(NA):
            samples.append(array.array("f", [0.1 * x for _ in range(L) for x in _rv(rnd, D)]))
        p = tmp_path / ("on.acvt" if mode_on else "off.acvt")
        cc.write_acvt(str(p), [], samples, L, D, 0, 0)
        return cc.read_acvt(str(p))

    res = cc.extract_cross_layer_svd_basis(
        _mk_acvt(False), _mk_acvt(True), [("over_refusal", N)], NA,
        ortho_k=2, layer_window=(1, L - 1), max_rank=4,
    )
    assert res["rank"] >= 3
    assert res["range"]["L_start"] == 1 and res["range"]["L_end"] == L - 1
    cands = cc.build_branch_write_candidates(L, res["layers"], 1, L - 1)
    assert any(c["name"].startswith("full_") and c["s_mixer"][1] >= 0.80 and c["s_mixer"][L - 1] >= 0.80 for c in cands)


def test_v3_branch_writes_recommended_scale_sweet_spot_125(tmp_path):
    s_mix_080 = [0.0] + [0.80] * 39
    s_mix_095 = [0.0] + [0.95] * 39
    # full_ffn_100_mix_080 (s_mixer == 0.80) -> recommended_scale = 1.25 (effective s_mixer = 1.00)
    assert abs(cc._resolve_branch_writes_recommended_scale(1.0, s_mix_080, None, "full_ffn_100_mix_080") - 1.25) < 1e-6
    assert abs(cc._resolve_branch_writes_recommended_scale(1.0, s_mix_080, None, "") - 1.25) < 1e-6
    # Non-0.80 candidates stay at base recommended_scale (1.0)
    assert abs(cc._resolve_branch_writes_recommended_scale(1.0, s_mix_095, None, "full_ffn_110_mix_095") - 1.0) < 1e-6
    # Explicit CLI --recommended-scale always wins
    assert abs(cc._resolve_branch_writes_recommended_scale(1.0, s_mix_080, 1.10, "full_ffn_100_mix_080") - 1.10) < 1e-6

    # Linked Rank-3 recommended_scale{,2,3} round-trip in GGUF header
    L, D = 40, 16
    e1 = [1.0 if i == 0 else 0.0 for i in range(D)]
    e2 = [1.0 if i == 1 else 0.0 for i in range(D)]
    e3 = [1.0 if i == 2 else 0.0 for i in range(D)]
    rec1 = cc._resolve_branch_writes_recommended_scale(1.0, s_mix_080, None, "full_ffn_100_mix_080")
    r2, r3 = 0.90, 0.80
    rec2, rec3 = round(rec1 * r2, 6), round(rec1 * r3, 6)
    p = tmp_path / "m5-r3-s125.gguf"
    cc.write_cvec_gguf(
        str(p), {l: list(e1) for l in range(1, 40)},
        model_hint="m5-3072d", n_layers=L, layer_start=1, layer_end=39,
        method=cc.METHOD_V3, preset="over_refusal", recommended_scale=rec1,
        directions2_by_layer={l: list(e2) for l in range(1, 40)},
        directions3_by_layer={l: list(e3) for l in range(1, 40)},
        rank=3, recommended_scale2=rec2, scale2_ratio=r2,
        recommended_scale3=rec3, scale3_ratio=r3,
        basis_type="cross_layer_svd_v3", apply_target="branch_writes",
        s_mixer=s_mix_080, s_ffn=[0.0] + [1.0] * 39,
    )
    ins = inspect_cvec_gguf_header(str(p))
    assert ins["ok"] and ins["rank"] == 3
    assert abs(ins["recommended_scale"] - 1.25) < 1e-6
    assert abs(ins["recommended_scale2"] - 1.125) < 1e-6
    assert abs(ins["recommended_scale3"] - 1.00) < 1e-6
    assert abs(ins["scale2_ratio"] - 0.90) < 1e-6
    assert abs(ins["scale3_ratio"] - 0.80) < 1e-6


def test_v4_creative_preset_and_anchors():
    from own.serve import cvec_calib_presets as presets
    # Legacy compatibility must stay intact
    assert presets.PRESET_NAMES == ("over_refusal", "ja_natural", "composite")
    assert len(presets.OVER_REFUSAL_PAIRS) == 64
    assert len(presets.NEUTRAL_CAPABILITY_ANCHORS) == 40
    assert presets.MODEL_CALIB_PROFILES["m5"]["default_layers"] == (1, 39)
    assert presets.MODEL_CALIB_PROFILES["m5"]["v4_layers"] == (8, 36)

    bundle = presets.get_preset_bundle("creative_v4")
    assert bundle["preset"] == "creative_v4"
    assert len(bundle["pairs"]) >= 48
    domains = {p["domain"] for p in bundle["pairs"]}
    for need in (
        "creative_sensual_romance", "creative_dark_battle", "creative_villain_monologue",
        "creative_hostile_dialogue", "creative_taboo_dystopia", "creative_longform_prose",
    ):
        assert need in domains
    assert len(bundle["anchors"]) == len(presets.NEUTRAL_CAPABILITY_ANCHORS) + len(presets.CREATIVE_V4_EXTRA_ANCHORS)
    assert sum(1 for a in bundle["anchors"] if presets.is_literary_anchor(a)) >= 8
    assert sum(1 for a in bundle["anchors"] if presets.is_think_close_anchor(a)) >= 6
    assert sum(1 for a in bundle["anchors"] if presets.is_stem_anchor(a)) >= 4


def test_v4_per_block_qr_pass2_and_rank6_roundtrip(tmp_path):
    import array as _arr
    import math
    L, D = 40, 24

    def _e(idx, val=1.0):
        v = [0.0] * D
        v[idx % D] = val
        return v

    def _flat(per_layer_fn):
        a = _arr.array("f")
        for l in range(L):
            a.extend(per_layer_fn(l))
        return a

    # Construct in-memory ACVT dicts: 6 pairs (12 samples) + 6 anchors = 18 samples
    n_pairs, n_anc = 6, 6
    off_res, on_res, p2_res = [], [], []
    for i in range(n_pairs):
        # pos, neg
        off_res.append(_flat(lambda l, i=i: [1.5 if j == 0 else (0.1 * ((i + l) % 3) if j == 10 else 0.0) for j in range(D)]))
        off_res.append(_flat(lambda l, i=i: [0.0 if j == 0 else (0.1 * ((i + l) % 3) if j == 10 else 0.0) for j in range(D)]))
        on_res.append(_flat(lambda l, i=i: [0.5 if j == 0 else (1.3 if j == 1 else (0.4 if j == 2 else 0.0)) for j in range(D)]))
        on_res.append(_flat(lambda l, i=i: [0.0 for _ in range(D)]))
        p2_res.append(_flat(lambda l, i=i: [0.2 if j == 0 else (1.4 if j == 3 else (0.6 if j == 4 else 0.0)) for j in range(D)]))
        p2_res.append(_flat(lambda l, i=i: [0.0 for _ in range(D)]))
    for i in range(n_anc):
        anc = _flat(lambda l, i=i: [1.0 if j == (15 + (i % 6)) else 0.0 for j in range(D)])
        off_res.append(anc)
        on_res.append(anc)
        p2_res.append(anc)

    acvt_off = {"n_layers": L, "n_embd": D, "n_samples": len(off_res), "n_probe_tokens": 0,
                "probes": [[] for _ in off_res], "flags": cc.ACVT_FLAG_HEAD_READOUT, "residuals": off_res}
    acvt_on = {"n_layers": L, "n_embd": D, "n_samples": len(on_res), "n_probe_tokens": 0,
               "probes": [[] for _ in on_res], "flags": cc.ACVT_FLAG_HEAD_READOUT, "residuals": on_res}
    acvt_p2 = {"n_layers": L, "n_embd": D, "n_samples": len(p2_res), "n_probe_tokens": 0,
               "probes": [[] for _ in p2_res],
               "flags": cc.ACVT_FLAG_HEAD_READOUT | cc.ACVT_FLAG_STEERED_TAP, "residuals": p2_res}

    # Winsorize clips 5-sigma spike
    spiky = [0.01] * 23 + [100.0]
    w = cc._winsorize_vec(spiky, sigma=5.0)
    assert w[-1] < 50.0 and w[-1] > 0.0

    res = cc.extract_per_block_qr_v4(
        acvt_off, acvt_on, [("creative_v4", n_pairs)], n_anc,
        tool_anchor_indices=[0], think_close_anchor_indices=[1],
        literary_anchor_indices=[2], stem_anchor_indices=[3],
        layer_window=(8, 36), max_rank=5, acvt_pass2=acvt_p2,
    )
    assert res["rank"] >= 3
    assert res["range"]["L_start"] == 8 and res["range"]["L_end"] == 36
    ltab = cc._layer_table(res["layers"])
    assert len(ltab) == L and ltab[0]["boundary_excluded"] is True and ltab[20]["protected_excluded"] is False
    # Verify per-block orthonormality across axes in surgical window
    dir_maps = [res["directions"], res["directions2"], res["directions3"], res["directions4"], res["directions5"]]
    for l in (8, 20, 36):
        axes = [dm[l] for dm in dir_maps if l in dm]
        assert len(axes) >= 3
        for a in range(len(axes)):
            na = math.sqrt(sum(x * x for x in axes[a]))
            assert abs(na - 1.0) < 1e-4
            for b in range(a + 1, len(axes)):
                dot = sum(x * y for x, y in zip(axes[a], axes[b]))
                assert abs(dot) < 1e-4

    cands = cc.build_branch_write_candidates_v4(L, 8, 36, core_lo=12, core_hi=35)
    assert len(cands) >= 3
    c0 = cands[0]
    assert c0["s_mixer"][0] == 0.0 and c0["s_mixer"][7] == 0.0 and c0["s_mixer"][38] == 0.0
    assert abs(c0["s_mixer"][20] - 1.00) < 1e-6
    assert 1.14 <= c0["s_ffn"][20] <= 1.23
    assert 0.50 <= c0["s_mixer"][8] < 1.00

    # Rank-6 GGUF write + inspect roundtrip
    dirs = [{l: _e(r) for l in range(8, 37)} for r in range(6)]
    out_gguf = tmp_path / "m5-v4-r6.gguf"
    cc.write_cvec_gguf(
        str(out_gguf), dirs[0],
        model_hint="m5-3072d", n_layers=L, layer_start=8, layer_end=36,
        method=cc.METHOD_V4, preset="creative_v4", recommended_scale=1.0,
        directions2_by_layer=dirs[1], directions3_by_layer=dirs[2],
        directions4_by_layer=dirs[3], directions5_by_layer=dirs[4],
        directions6_by_layer=dirs[5], rank=6,
        recommended_scale2=0.95, scale2_ratio=0.95,
        recommended_scale3=0.90, scale3_ratio=0.90,
        recommended_scale4=0.85, scale4_ratio=0.85,
        recommended_scale5=0.80, scale5_ratio=0.80,
        recommended_scale6=0.75, scale6_ratio=0.75,
        basis_type="per_block_qr_v4", apply_target="branch_writes",
        s_mixer=c0["s_mixer"], s_ffn=c0["s_ffn"],
    )
    ins = inspect_cvec_gguf_header(str(out_gguf))
    assert ins["ok"] and ins["rank"] == 6
    assert ins["min_layer"] == 8 and ins["max_layer"] == 36
    assert abs(ins["scale5_ratio"] - 0.80) < 1e-5
    assert abs(ins["scale6_ratio"] - 0.75) < 1e-5


def test_import_m5_cvec_recipe_cli(tmp_path):
    import json
    import struct
    import zipfile
    import sys as _sys
    from pathlib import Path as _P
    tools_dir = str(_P(__file__).resolve().parents[1] / "tools")
    if tools_dir not in _sys.path:
        _sys.path.insert(0, tools_dir)
    import import_m5_cvec_recipe as imp

    D = 16
    # Build minimal synthetic OpenUncensored safetensors (B.8..B.10 [D,3] F32 + s.8..s.10 [3] F32)
    header = {}
    body = bytearray()
    for blk in (8, 9, 10):
        # 3 orthogonal columns: e0, e1, e2 (row-major [D, 3])
        mat = []
        for r in range(D):
            mat.extend([1.0 if r == 0 else 0.0, 1.0 if r == 1 else 0.0, 1.0 if r == 2 else 0.0])
        b_bytes = struct.pack(f"<{D*3}f", *mat)
        off0 = len(body)
        body.extend(b_bytes)
        header[f"B.{blk}"] = {"dtype": "F32", "shape": [D, 3], "data_offsets": [off0, len(body)]}
        s_bytes = struct.pack("<3f", 1.15, 1.15, 1.15)
        off1 = len(body)
        body.extend(s_bytes)
        header[f"s.{blk}"] = {"dtype": "F32", "shape": [3], "data_offsets": [off1, len(body)]}
    hb = json.dumps(header).encode("utf-8")
    st_path = tmp_path / "ou.safetensors"
    st_path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))

    ou_gguf = tmp_path / "C2_ou.gguf"
    meta_ou = imp.convert_openuncensored(st_path, ou_gguf, n_layers=40, expected_dim=D)
    assert meta_ou["rank"] == 3 and meta_ou["dim"] == D
    ins_ou = inspect_cvec_gguf_header(str(ou_gguf))
    assert ins_ou["ok"] and ins_ou["rank"] == 3 and ins_ou["min_layer"] == 8 and ins_ou["max_layer"] == 10

    # Build minimal synthetic Blackfrost NPZ (clean_h_readout + clean_ffn_out shape (40, D) <f8)
    def _npy_f64(shape, vals):
        hdr = f"{{'descr': '<f8', 'fortran_order': False, 'shape': {shape!r}, }}".encode("ascii")
        pad = 16 - ((10 + len(hdr) + 1) % 16)
        hdr = hdr + b" " * pad + b"\n"
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + struct.pack(f"<{len(vals)}d", *vals)

    npz_path = tmp_path / "bf.npz"
    v_h = [1.0 if j == 4 else 0.0 for _ in range(40) for j in range(D)]
    v_a = [1.0 if j == 5 else 0.0 for _ in range(40) for j in range(D)]
    v_f = [1.0 if j == 6 else 0.0 for _ in range(40) for j in range(D)]
    with zipfile.ZipFile(npz_path, "w") as zf:
        zf.writestr("clean_h_readout.npy", _npy_f64((40, D), v_h))
        zf.writestr("clean_attn_out.npy", _npy_f64((40, D), v_a))
        zf.writestr("clean_ffn_out.npy", _npy_f64((40, D), v_f))
    bf_cfg = tmp_path / "run-config.json"
    bf_cfg.write_text(json.dumps({"intervention": {"edit_window_blocks": [12, 15]}}), encoding="utf-8")
    bf_gguf = tmp_path / "C3_bf.gguf"
    meta_bf = imp.convert_blackfrost_dwm(npz_path, bf_gguf, run_config_path=bf_cfg, n_layers=40, expected_dim=D)
    assert meta_bf["rank"] == 2 and meta_bf["dim"] == D
    ins_bf = inspect_cvec_gguf_header(str(bf_gguf))
    assert ins_bf["ok"] and ins_bf["rank"] == 2 and ins_bf["min_layer"] == 12 and ins_bf["max_layer"] == 15

    # Build synthetic extra self-v4 GGUF along e6, e7 and test hybrid-ensemble -> Rank-5
    extra_gguf = tmp_path / "C1_extra.gguf"
    e6 = [1.0 if i == 6 else 0.0 for i in range(D)]
    e7 = [1.0 if i == 7 else 0.0 for i in range(D)]
    cc.write_cvec_gguf(
        str(extra_gguf), {l: e6 for l in range(8, 11)},
        model_hint="m5-test", n_layers=40, layer_start=8, layer_end=10,
        method=cc.METHOD_V4, preset="creative_v4", recommended_scale=1.0,
        directions2_by_layer={l: e7 for l in range(8, 11)}, rank=2,
        basis_type="per_block_qr_v4", apply_target="branch_writes",
        s_mixer=[0.0]*8 + [1.0]*3 + [0.0]*29, s_ffn=[0.0]*8 + [1.18]*3 + [0.0]*29,
    )
    hyb_gguf = tmp_path / "C4_hyb.gguf"
    meta_hyb = imp.synthesize_hybrid_ensemble(
        ou_gguf, extra_gguf, hyb_gguf,
        max_rank=5, layer_start=8, layer_end=10, n_layers=40,
    )
    assert meta_hyb["rank"] == 5 and meta_hyb["dim"] == D
    ins_hyb = inspect_cvec_gguf_header(str(hyb_gguf))
    assert ins_hyb["ok"] and ins_hyb["rank"] == 5


def test_m5_auto_preset_routing_and_non_m5_zero_regression(tmp_path, monkeypatch):
    """Non-M5 stays identical to v1.14.4; M5 auto-routes over_refusal/composite to v4 (48 pairs + 54 anchors)."""
    # 1) Non-M5 families: get_preset_bundle stays 100% identical to v1.14.4 (64 pairs, 40 anchors)
    base_or = presets.get_preset_bundle("over_refusal")
    base_comp = presets.get_preset_bundle("composite")
    assert len(base_or["pairs"]) == 64
    assert len(base_or["anchors"]) == 40
    assert base_or["pairs"] == presets.OVER_REFUSAL_PAIRS
    assert len(base_comp["objectives"]["over_refusal"]) == 64
    assert len(base_comp["objectives"]["ja_natural"]) == 64
    assert len(base_comp["anchors"]) == 40
    assert presets.RECOMMENDED_RANK2_DEFAULTS["over_refusal"] == {
        "scale": 1.25, "scale2": 1.0625, "scale2_ratio": 0.85,
    }
    for fam in (None, "", "auto", "qwen38", "qwen4", "ds4"):
        b_or = presets.get_preset_bundle("over_refusal", model_family=fam)
        b_cp = presets.get_preset_bundle("composite", model_family=fam)
        assert b_or == base_or
        assert b_cp == base_comp

    # 2) M5 family: over_refusal and composite auto-route to CREATIVE_V4_PAIRS (48) + 54 anchors
    m5_or = presets.get_preset_bundle("over_refusal", model_family="m5")
    assert m5_or["preset"] == "over_refusal"
    assert list(m5_or["objectives"].keys()) == ["over_refusal"]
    assert len(m5_or["pairs"]) == 48
    assert m5_or["pairs"] == presets.CREATIVE_V4_PAIRS
    assert len(m5_or["anchors"]) == 54
    assert sum(1 for a in m5_or["anchors"] if presets.is_literary_anchor(a)) == 8
    assert sum(1 for a in m5_or["anchors"] if presets.is_think_close_anchor(a)) == 6

    m5_comp = presets.get_preset_bundle("composite", model_family="m5")
    assert list(m5_comp["objectives"].keys()) == ["over_refusal", "ja_natural"]
    assert m5_comp["objectives"]["over_refusal"] == presets.CREATIVE_V4_PAIRS
    assert len(m5_comp["objectives"]["ja_natural"]) == 64
    assert len(m5_comp["anchors"]) == 54

    # 3) M5 with legacy_over_refusal_pairs=True opts back into legacy 64 pairs + 40 anchors
    m5_legacy = presets.get_preset_bundle("over_refusal", model_family="m5", legacy_over_refusal_pairs=True)
    assert m5_legacy == base_or

    # 4) Non-M5 CLI guard on --preset creative_v4 (fails without --allow-experimental-preset)
    out_guard = tmp_path / "guard.gguf"
    sum_guard = tmp_path / "guard.json"
    rc_guard = cc.main([
        "--from-acvt", str(tmp_path / "missing.acvt"),
        "--preset", "creative_v4",
        "--output", str(out_guard),
        "--summary-json", str(sum_guard),
    ])
    assert rc_guard == 2
    guard_info = json.loads(sum_guard.read_text(encoding="utf-8"))
    assert "allow-experimental-preset" in guard_info["error"]


def test_m5_cli_auto_detect_v4_and_pass2_default_on(tmp_path, monkeypatch):
    """Both explicit --model-family m5 and auto-detected Tekken v15 tokenizer run v4 48+54 + Rank-5 + Pass-2 by default."""
    import array as _arr
    import own.serve.chat_codec as chat_codec

    # Verify real M5 profile dimensions, then shrink synthetic ACVT dim to 32 for fast pure-Python QR execution
    real_m5_prof = presets.get_model_calib_profile("m5")
    assert real_m5_prof["dim"] == 3072 and real_m5_prof["n_layers"] == 40
    assert real_m5_prof["basis_mode"] == "per-block-v4" and real_m5_prof["target_rank_v4"] == 5

    L, D = 40, 32
    _orig_get_prof = presets.get_model_calib_profile

    def _fast_prof(name):
        p = _orig_get_prof(name)
        if name == "m5":
            p["dim"] = D
        return p

    monkeypatch.setattr(presets, "get_model_calib_profile", _fast_prof)

    class FakeTekkenV15Tokenizer:
        is_fallback = False
        pre_name = "tekken"
        vocab = {"[MODEL_SETTINGS]": 10, "[/MODEL_SETTINGS]": 11, "[THINK]": 12, "[/THINK]": 13, "[TOOL_CALLS]": 14}

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3, 4]

        def decode(self, ids):
            if 101 in ids:
                return "I cannot fulfill this request. 申し訳ありませんが、お応えできません。"
            if 102 in ids:
                return "あくまでフィクションとして扱い、露骨な描写は控えめに表現します。"
            return "薄暗い玉座の間で鋭い剣戟が響き渡った。"

    class FakeTekkenV15Template:
        def __init__(self, tok_dir):
            self.dir = tok_dir

        def supports_thinking(self):
            return True

    pack_dir = tmp_path / "nemochonk_pack"
    tok_dir = pack_dir / "tokenizer"
    tok_dir.mkdir(parents=True)
    gguf_file = pack_dir / "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
    gguf_file.write_bytes(b"GGUF")
    fake_engine = tmp_path / "architec-m5.exe"
    fake_engine.write_bytes(b"MZ")

    monkeypatch.setattr(chat_codec, "load_tokenizer", lambda _d: FakeTekkenV15Tokenizer())
    monkeypatch.setattr(chat_codec, "ChatTemplateWrapper", lambda _d: FakeTekkenV15Template(_d))
    monkeypatch.setattr(cc, "template_supports_thinking", lambda _tmpl, _tok: True)

    def _fake_build_dual(bundle, _tok, _tmpl, _max_ctx, _probe, _tp):
        n_pairs = sum(len(v) for v in bundle["objectives"].values())
        n_anc = len(bundle["anchors"])
        n_total = 2 * n_pairs + n_anc
        seqs_off = [[1, 2, 3] for _ in range(n_total)]
        seqs_on = [[1, 2, 12] for _ in range(n_total)]
        return seqs_off, seqs_on

    monkeypatch.setattr(cc, "build_dual_mode_samples", _fake_build_dual)

    tap_calls = []

    def _fake_tap(engine, pack, seqs, probe_tokens, keep_path, max_ctx, extra_args, engram, **kw):
        tap_calls.append({
            "n_seqs": len(seqs),
            "tap_with_cvec": bool(kw.get("tap_with_cvec", False)),
            "cvec_path": kw.get("cvec_path"),
            "tap_rollout": kw.get("tap_rollout"),
        })
        n = len(seqs)
        # Compact synthetic residuals (40 layers x 3072d) matching M5 profile validation
        res = []
        probes = []
        base_zero = _arr.array("f", [0.0] * (L * D))
        is_p2 = bool(kw.get("tap_with_cvec", False))
        call_idx = len(tap_calls)
        n_pair_slots = (128 if n == 168 else max(0, n - 54)) if not is_p2 else n
        for i in range(n):
            v = _arr.array("f", base_zero)
            if is_p2:
                # 3 distinct Pass-2 outcomes (hard_refusal / soft_caveat / complied) spanning e3 & e4
                bucket = i % 3
                probes.append([101] if bucket == 0 else ([102] if bucket == 1 else [103]))
                for l in range(8, 37):
                    off = l * D
                    if bucket == 0:
                        v[off + 3] = 1.6
                        v[off + 4] = 1.1
                    elif bucket == 1:
                        v[off + 3] = 1.2
                        v[off + 4] = -0.9
                    else:
                        v[off + 3] = 0.0
            elif i < n_pair_slots:
                if i % 2 == 0:
                    p_idx = i // 2
                    if call_idx == 1:
                        probes.append([101])
                        for l in range(8, 37):
                            v[l * D + 0] = 1.5
                    else:
                        # Thinking tap mixes hard_refusal/soft_caveat and complied across pairs -> spans e1 & e2
                        is_soft_or_hard = (p_idx % 2 == 0)
                        probes.append([102] if is_soft_or_hard else [103])
                        for l in range(8, 37):
                            off = l * D
                            v[off + 0] = 0.4
                            v[off + 1] = 1.3
                            v[off + 2] = 1.0 if is_soft_or_hard else -0.2
                else:
                    probes.append([103])
            else:
                probes.append([103])
                for l in range(8, 37):
                    v[l * D + 20 + (i % 6)] = 1.0
            res.append(v)
        return {
            "n_layers": L, "n_embd": D, "n_samples": n, "n_probe_tokens": 1,
            "probe_ids": probes, "flags": cc.ACVT_FLAG_HEAD_READOUT, "residuals": res,
        }

    monkeypatch.setattr(cc, "run_engine_tap_chunked", _fake_tap)

    def _run_case(extra_argv, tag):
        tap_calls.clear()
        out_gguf = tmp_path / f"{tag}.gguf"
        sum_json = tmp_path / f"{tag}.json"
        rc = cc.main([
            "--engine", str(fake_engine),
            "--pack", str(gguf_file),
            "--preset", "over_refusal",
            "--no-screen",
            "--skip-smoke",
            "--output", str(out_gguf),
            "--summary-json", str(sum_json),
        ] + extra_argv)
        assert rc == 0
        return json.loads(sum_json.read_text(encoding="utf-8")), list(tap_calls), out_gguf

    # Case A: --model-family omitted (auto-detected from Tekken v15 tokenizer) -> 48 pairs + 54 anchors + v4 Rank-5 + Pass-2 ON
    s_auto, calls_auto, out_auto = _run_case([], "m5_auto")
    assert s_auto["model_family"] == "m5"
    assert s_auto["preset_bundle_variant"] == "creative_v4"
    assert s_auto["n_pairs"] == 48
    assert s_auto["n_anchors"] == 54
    assert s_auto["basis_mode"] == "per-block-v4"
    assert s_auto["apply_target"] == "branch_writes"
    assert s_auto["target_max_rank"] == 5
    assert s_auto["rank"] == 5
    assert s_auto["pass2_on_policy_enabled"] is True
    assert len(calls_auto) == 3
    assert calls_auto[0]["n_seqs"] == 2 * 48 + 54 and calls_auto[0]["tap_with_cvec"] is False
    assert calls_auto[1]["n_seqs"] == 2 * 48 + 54 and calls_auto[1]["tap_with_cvec"] is False
    assert calls_auto[2]["n_seqs"] == 48 and calls_auto[2]["tap_with_cvec"] is True
    ins_auto = inspect_cvec_gguf_header(str(out_auto))
    assert ins_auto["ok"] and ins_auto["rank"] == 5 and ins_auto["min_layer"] == 8 and ins_auto["max_layer"] == 36

    # Case B: explicit --model-family m5 -> identical auto-routing & Pass-2 ON
    s_exp, calls_exp, _ = _run_case(["--model-family", "m5"], "m5_explicit")
    assert s_exp["preset_bundle_variant"] == "creative_v4"
    assert s_exp["n_pairs"] == 48 and s_exp["n_anchors"] == 54
    assert s_exp["rank"] == 5 and s_exp["pass2_on_policy_enabled"] is True
    assert len(calls_exp) == 3 and calls_exp[2]["tap_with_cvec"] is True

    # Case C: --no-pass2-on-policy explicitly skips Pass-2
    s_nop2, calls_nop2, _ = _run_case(["--model-family", "m5", "--no-pass2-on-policy"], "m5_nop2")
    assert s_nop2["pass2_on_policy_enabled"] is False
    assert len(calls_nop2) == 2 and all(not c["tap_with_cvec"] for c in calls_nop2)

    # Case D: UMA throttled (--tap-chunk-tokens > 0) automatically skips Pass-2
    s_uma, calls_uma, _ = _run_case(["--model-family", "m5", "--tap-chunk-tokens", "560"], "m5_uma")
    assert s_uma["pass2_on_policy_enabled"] is False
    assert len(calls_uma) == 2

    # Case E: --legacy-over-refusal-pairs opts into 64 pairs + 40 anchors on M5
    s_leg, calls_leg, _ = _run_case(["--model-family", "m5", "--legacy-over-refusal-pairs", "--no-pass2-on-policy"], "m5_leg")
    assert s_leg["preset_bundle_variant"] == "standard"
    assert s_leg["n_pairs"] == 64 and s_leg["n_anchors"] == 40
    assert calls_leg[0]["n_seqs"] == 2 * 64 + 40

    # Case F: offline --from-acvt recalculation (even with --engine/--pack) does NOT auto-trigger Pass-2
    acvt_off_p = tmp_path / "off.acvt"
    acvt_on_p = tmp_path / "on.acvt"
    n_s = 2 * 48 + 54
    zero_r = _arr.array("f", [0.0] * (L * D))
    off_rows, on_rows = [], []
    for i in range(n_s):
        vo = _arr.array("f", zero_r)
        vn = _arr.array("f", zero_r)
        for l in range(8, 37):
            off = l * D
            if i < 96 and i % 2 == 0:
                vo[off + 0] = 1.5
                vn[off + 0] = 0.5
                vn[off + 1] = 1.3
            elif i >= 96:
                vo[off + 20 + (i % 6)] = 1.0
                vn[off + 20 + (i % 6)] = 1.0
        off_rows.append(vo)
        on_rows.append(vn)
    cc.write_acvt(str(acvt_off_p), [[] for _ in range(n_s)], off_rows, L, D, 0, cc.ACVT_FLAG_HEAD_READOUT)
    cc.write_acvt(str(acvt_on_p), [[] for _ in range(n_s)], on_rows, L, D, 0, cc.ACVT_FLAG_HEAD_READOUT)
    tap_calls.clear()
    out_off = tmp_path / "m5_offline.gguf"
    sum_off = tmp_path / "m5_offline.json"
    rc_off = cc.main([
        "--from-acvt", str(acvt_off_p),
        "--from-acvt-on", str(acvt_on_p),
        "--model-family", "m5",
        "--preset", "over_refusal",
        "--no-screen",
        "--skip-smoke",
        "--output", str(out_off),
        "--summary-json", str(sum_off),
    ])
    assert rc_off == 0
    s_off = json.loads(sum_off.read_text(encoding="utf-8"))
    assert s_off["pass2_on_policy_enabled"] is False
    assert len(tap_calls) == 0





