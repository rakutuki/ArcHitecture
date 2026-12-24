# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Tests for tools/build_pack.py and tools/prepare_model.py on synthetic GGUF files."""
import json
from pathlib import Path
import os
import random
import struct
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)

import build_pack as bp  # noqa: E402
import audit_zero_deps as azd  # noqa: E402
import package_release as pr  # noqa: E402
import prepare_model as pm  # noqa: E402
from own.serve.bpe_tokenizer import BpeTokenizer, _bytes_to_unicode  # noqa: E402

N_EXPERT = 3


# ---------------------------------------------------------------- synthetic GGUF writer
def _s(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, vt, val):
    out = _s(key) + struct.pack("<I", vt)
    if vt == 8:
        return out + _s(val)
    if vt == 4:
        return out + struct.pack("<I", val)
    if vt == 7:
        return out + struct.pack("<?", val)
    if vt == 9:  # (elem type, list)
        et, items = val
        out += struct.pack("<IQ", et, len(items))
        for it in items:
            out += _s(it) if et == 8 else struct.pack("<i", it)
        return out
    raise AssertionError(vt)


def write_gguf(path, kvs, tensors, align=32):
    """kvs: [(key, type, value)]; tensors: [(name, dims, ggml_type, bytes)]."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    head += b"".join(_kv(*k) for k in kvs)
    off, infos, datas = 0, b"", []
    for name, dims, tt, data in tensors:
        be, bb = bp.block_geometry(tt)
        n = 1
        for d in dims:
            n *= d
        assert len(data) == n // be * bb, name
        infos += _s(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        infos += struct.pack("<IQ", tt, off)
        datas.append((off, data))
        off = (off + len(data) + align - 1) // align * align
    blob = head + infos
    blob += b"\0" * (-len(blob) % align)
    body = bytearray(off)
    for o, d in datas:
        body[o:o + len(d)] = d
    with open(path, "wb") as f:
        f.write(blob + bytes(body))


def rnd(seed, n):
    return random.Random(seed).randbytes(n)


def bf16_bytes(vals):
    return struct.pack("<%dH" % len(vals), *[struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in vals])


def exps_data(seed, per, n=N_EXPERT):
    return [rnd(seed * 100 + e, per) for e in range(n)]


@pytest.fixture()
def shards(tmp_path):
    chars = _bytes_to_unicode()
    byte_toks = [chars[b] for b in range(256)]
    toks = byte_toks + ["he", "hel", "hell", "hello", "<|im_end|>"]
    merges = ["h e", "he l", "hel l", "hell o"]
    types = [1] * 260 + [3]
    kvs = [
        ("general.architecture", 8, "synthetic"),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "qwen2"),
        ("tokenizer.ggml.tokens", 9, (8, toks)),
        ("tokenizer.ggml.merges", 9, (8, merges)),
        ("tokenizer.ggml.token_type", 9, (5, types)),
        ("tokenizer.ggml.eos_token_id", 4, 260),
        ("tokenizer.ggml.add_bos_token", 7, False),
        ("tokenizer.chat_template", 8, "{{ messages }}"),
    ]
    gate = exps_data(1, 220)   # IQ3_S [256,1,3]: 110 B per expert x 2 rows
    up = exps_data(2, 220)
    down = exps_data(3, 36)    # IQ4_NL [32,2,3]: 18 B x 2 rows
    gate_t = ("blk.0.ffn_gate_exps.weight", [256, 2, N_EXPERT], 21, b"".join(gate))
    up_t = ("blk.0.ffn_up_exps.weight", [256, 2, N_EXPERT], 21, b"".join(up))
    down_t = ("blk.0.ffn_down_exps.weight", [32, 2, N_EXPERT], 20, b"".join(down))
    f32 = struct.pack("<8f", *range(8))
    s1 = tmp_path / "m-00001-of-00002.gguf"
    s2 = tmp_path / "m-00002-of-00002.gguf"
    write_gguf(s1, kvs, [
        ("norm.weight", [8], 0, f32),
        ("w.bf16", [4, 2], 30, rnd(10, 16)),
        ("w.f16", [4, 2], 1, rnd(11, 16)),
        ("w.q8", [32, 2], 8, rnd(12, 68)),
        ("w.iq3s", [256, 1], 21, rnd(13, 110)),
        ("w.iq4nl", [32, 1], 20, rnd(14, 18)),
        gate_t, up_t,
    ])
    write_gguf(s2, [("general.alignment", 4, 64)], [
        ("per_layer_token_embd.weight", [4, 2], 1, rnd(15, 16)),
        down_t,
    ], align=64)
    return {"s1": s1, "s2": s2, "gate": gate, "up": up, "down": down, "f32": f32, "toks": toks, "tmp": tmp_path}


def test_block_geometry():
    assert bp.block_geometry(21) == (256, 110)
    assert bp.block_geometry(8) == (32, 34)
    assert bp.block_geometry(42) == (64, 18)
    with pytest.raises(ValueError):
        bp.block_geometry(99)


def test_gguf_parse(shards):
    g = bp.Gguf(shards["s2"])
    assert g.alignment == 64 and g.data_start % 64 == 0
    assert g.by_name["blk.0.ffn_down_exps.weight"].dims == [32, 2, N_EXPERT]
    g1 = bp.Gguf(shards["s1"])
    assert g1.kv["tokenizer.ggml.model"] == "gpt2" and len(g1.kv["tokenizer.ggml.tokens"]) == 261


@pytest.fixture()
def pack(shards):
    out = shards["tmp"] / "pack"
    summary = bp.build_pack(str(shards["s1"]), str(shards["s2"]), str(out))
    return out, summary


def test_dense_and_index(shards, pack):
    out, summary = pack
    lines = (out / "index.txt").read_text().splitlines()
    assert lines[0].startswith("# architec pack index v3 -- generated by tools/build_pack.py (native experts) from "
                               "m-00001-of-00002.gguf")
    rows = {}
    for ln in lines[2:]:
        f = ln.split()
        assert len(f) == 19, ln
        rows[f[0]] = [int(x) for x in f[1:]]
    h = lines[1].split()
    assert h[:3] == ["#", "align", "64"] and h[3] == "pool" and int(h[4]) == (out / "dense.bin").stat().st_size
    assert int(h[6]) == len(rows) == 6
    assert "per_layer_token_embd.weight" not in rows and not any("_exps" in n for n in rows)
    dense = (out / "dense.bin").read_bytes()
    r = rows["norm.weight"]  # file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits ...
    assert r[1] == 2 and r[2] == r[4] and r[3] == r[5] == 32 and r[6] == 8 and r[7] == 0 and r[8] == 0 and r[10] == 1
    assert dense[r[4]:r[4] + 32] == shards["f32"]
    assert rows["w.bf16"][1] == 4 and rows["w.f16"][1] == 5
    for n in ("w.bf16", "w.f16", "norm.weight"):
        assert rows[n][4] % 64 == 0
    for n in ("w.q8", "w.iq3s", "w.iq4nl"):
        q = rows[n]
        assert q[1] == 0 and q[2] == 0 and q[3] == 0 and q[5] == 0 and q[8] == 8 and q[10] == 32
    assert rows["w.bf16"][6:8] == [4, 2]
    assert rnd(10, 16) == dense[rows["w.bf16"][4]:rows["w.bf16"][4] + 16]
    assert summary["tensors"] == 6


def test_experts_bit_exact(shards, pack):
    out, summary = pack
    exp = (out / "experts.bin").read_bytes()
    want = b"".join(shards["gate"][e] + shards["up"][e] + shards["down"][e] for e in range(N_EXPERT))
    assert exp == want
    lines = (out / "native_experts.txt").read_text().splitlines()
    assert lines[0] == ("# architec native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                        "(n_expert 3, total %d)" % len(want))
    f = lines[1].split()
    g1, g2 = bp.Gguf(shards["s1"]), bp.Gguf(shards["s2"])
    assert [int(x) for x in f[:8]] == [0, 21, 20, 0, 220 * 2 + 36,
                                       g1.by_name["blk.0.ffn_gate_exps.weight"].abs_off,
                                       g1.by_name["blk.0.ffn_up_exps.weight"].abs_off,
                                       g2.by_name["blk.0.ffn_down_exps.weight"].abs_off]
    assert f[8] == "m-00001-of-00002.gguf,m-00001-of-00002.gguf,m-00002-of-00002.gguf"
    src = json.loads((out / "experts.bin.src.json").read_text())
    import hashlib
    assert src["sha256"] == hashlib.sha256(want).hexdigest() and src["bytes"] == len(want)
    assert [s["name"] for s in src["shards"]] == ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
    conv = json.loads((out / "conversions.json").read_text())
    assert len(conv["tensors"]) == 6


def test_tokenizer(shards, pack):
    out, _ = pack
    t = out / "tokenizer"
    vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["hello"] == 259 and len(vocab) == 261
    assert (t / "merges.txt").read_text().splitlines() == ["h e", "he l", "hel l", "hell o"]
    assert json.loads((t / "token_type.json").read_text())[260] == 3
    assert (t / "chat_template.jinja").read_text() == "{{ messages }}"
    meta = json.loads((t / "tokenizer.json").read_text())
    assert meta["model"] == "gpt2" and meta["vocab_size"] == 261 and meta["n_merges"] == 4
    assert meta["special_ids"]["tokenizer.ggml.eos_token_id"] == 260 and meta["add_bos_token"] is False
    tok = BpeTokenizer.from_dir(str(t))
    ids = tok.encode("hello")
    assert ids == [259] and tok.decode(ids) == "hello"
    assert tok.decode(tok.encode("hi there")) == "hi there"
    assert 260 in tok.eos_ids


def test_expert_profile(tmp_path):
    p = tmp_path / "prof.bin"
    bp.write_initial_expert_profile(str(p), n_layers=4, n_expert=5)
    b = p.read_bytes()
    assert b[:4] == b"STRP"
    assert struct.unpack_from("<5I", b, 4) == (1, 4, 5, 20, 20)
    assert len(b) == 4 + 20 + 20 * 4 + 20 * 4
    pairs = [struct.unpack_from("<2H", b, 24 + 4 * i) for i in range(20)]
    assert set(pairs) == {(l, e) for l in range(4) for e in range(5)}
    assert pairs[:4] == [(0, 0), (1, 0), (2, 0), (3, 0)]
    ranks = struct.unpack_from("<20i", b, 24 + 80)
    n_expert = 5
    assert sorted(ranks) == list(range(20))
    for rank_idx, (l, e) in enumerate(pairs):
        assert ranks[l * n_expert + e] == rank_idx


def _dequant_q8(raw, n):
    out = []
    for i in range(n // 32):
        blk = raw[i * 34:(i + 1) * 34]
        d = struct.unpack("<e", blk[:2])[0]
        out += [q * d for q in struct.unpack("<32b", blk[2:])]
    return out


@pytest.mark.parametrize("use_numpy", [True, False])
def test_mmproj(tmp_path, monkeypatch, use_numpy):
    if use_numpy and bp._np is None:
        pytest.skip("numpy not installed")
    if not use_numpy:
        monkeypatch.setattr(bp, "_np", None)
    r = random.Random(7)
    w = [r.uniform(-1, 1) for _ in range(64 * 4)]
    w_bf = [struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0] & 0xFFFF0000))[0]
            for v in w]
    bias = [0.5, -0.25, 1.0, 2.0]
    patch = [r.uniform(-1, 1) for _ in range(32 * 4)]
    src, dst = tmp_path / "mm_bf16.gguf", tmp_path / "mm_q8.gguf"
    write_gguf(src, [("general.architecture", 8, "clip"), ("clip.vision.block_count", 4, 1)], [
        ("v.blk.0.attn_q.weight", [64, 4], 30, bf16_bytes(w_bf)),
        ("v.blk.0.attn_q.bias", [4], 30, bf16_bytes(bias)),
        ("v.patch_embd.weight", [32, 4], 30, bf16_bytes(patch)),
        ("v.ln.weight", [4], 0, struct.pack("<4f", 1, 2, 3, 4)),
    ])
    stats = bp.convert_mmproj_to_q8_0(str(src), str(dst))
    assert stats == {"q8_0": 1, "f32": 2, "kept": 1}
    g = bp.Gguf(dst)
    assert g.kv == bp.Gguf(src).kv
    assert g.by_name["v.blk.0.attn_q.weight"].type == 8
    assert g.by_name["v.blk.0.attn_q.bias"].type == 0
    assert g.by_name["v.patch_embd.weight"].type == 0
    assert g.by_name["v.ln.weight"].type == 0
    with open(dst, "rb") as f:
        t = g.by_name["v.blk.0.attn_q.weight"]
        f.seek(t.abs_off)
        got = _dequant_q8(f.read(t.nbytes), 256)
        assert max(abs(a - b) for a, b in zip(got, w_bf)) < 0.02
        t = g.by_name["v.blk.0.attn_q.bias"]
        f.seek(t.abs_off)
        assert list(struct.unpack("<4f", f.read(16))) == bias
        t = g.by_name["v.patch_embd.weight"]
        f.seek(t.abs_off)
        assert len(f.read(t.nbytes)) == 32 * 4 * 4
    for t in g.tensors:
        assert t.abs_off % g.alignment == 0


def test_write_config_only(tmp_path, capsys):
    assert pm.main(["--root", str(tmp_path), "--write-config-only"]) == 0
    raw = (tmp_path / "config" / "architec.json").read_text()
    cfg = json.loads(raw)
    assert str(tmp_path) not in raw and str(tmp_path).replace("\\", "/") not in raw

    def strings(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from strings(v)
        elif isinstance(x, list):
            for v in x:
                yield from strings(v)

    for s in strings(cfg):
        assert not os.path.isabs(s) and ":\\" not in s and not s.startswith("/"), s
    a = cfg["args"]
    assert a[a.index("--pack") + 1] == "data/packs/iq3_s"
    assert a[a.index("--native") + 1].endswith("00001-of-00002.gguf")
    assert a[a.index("--ple-gguf") + 1].endswith("00002-of-00002.gguf")
    assert a[a.index("--spec") + 1] == "4" and a[a.index("--max-context") + 1] == "262144"
    assert a[a.index("--kv") + 1] == "int8" and a[a.index("--expert-cache") + 1] == "auto"
    assert cfg["exe"] == "build/architec.exe" and cfg["keepwarm"] == 25
    assert cfg["conversation_save_compress"] is True
    assert cfg["vision"]["mmproj"].endswith("mmproj-Qwen3.8-Flash-Next-Q8_0.gguf")
    assert cfg["vision"]["model"].endswith("00001-of-00002.gguf") and cfg["vision"]["gpu"] is False
    assert cfg["vision"]["max_tokens"] == 1024
    assert cfg["env"]["ZES_ENABLE_SYSMAN"] == "1" and cfg["env"]["ARCHI_KVA"] == "1"
    assert cfg["model_name"] == "architec-iq3-s"
    assert not [k for k in cfg["env"] if k.startswith("STRATA_")]
    assert len([k for k in cfg["env"] if k.startswith("ARCHI_")]) == 8
    assert len(cfg["env"]) == 9


def test_config_no_vision_and_engine_detect(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "architec.exe").write_bytes(b"")
    pm.main(["--root", str(tmp_path), "--write-config-only", "--no-vision"])
    cfg = json.loads((tmp_path / "config" / "architec.json").read_text())
    assert cfg["exe"] == "bin/architec.exe" and "vision" not in cfg


def test_check_only(tmp_path, capsys):
    assert pm.main(["--root", str(tmp_path), "--check-only"]) == 1
    assert "MISSING" in capsys.readouterr().out


def test_download_resume(tmp_path, monkeypatch):
    payload = rnd(99, 5000)
    calls = []

    class Resp:
        def __init__(self, data, status):
            self.data, self.status, self.pos = data, status, 0

        def read(self, n):
            b = self.data[self.pos:self.pos + n]
            self.pos += len(b)
            return b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout=0):
        rng = req.get_header("Range")
        calls.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        return Resp(payload[start:], 206 if rng else 200)

    monkeypatch.setattr(pm.urllib.request, "urlopen", fake)
    dest = tmp_path / "x.gguf"
    (tmp_path / "x.gguf.part").write_bytes(payload[:1200])
    pm.download("https://example.invalid/x", str(dest), len(payload), log=lambda *_: None)
    assert dest.read_bytes() == payload and calls == ["bytes=1200-"] and not (tmp_path / "x.gguf.part").exists()
    pm.download("https://example.invalid/x", str(dest), len(payload), log=lambda *_: None)
    assert len(calls) == 1  # already complete: skipped


# ---------------------------------------------------------------- package_release
def _fake_repo(tmp_path):
    repo = tmp_path / "repo"  # no .git: the source archive takes the tree-walk path
    (repo / "own" / "serve").mkdir(parents=True)
    (repo / "own" / "serve" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    return repo


def test_package_src_only_then_verify(tmp_path, monkeypatch, capsys):
    repo = _fake_repo(tmp_path)
    out = tmp_path / "dist"
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--repo", str(repo), "--out-dir", str(out), "--src-only"])
    assert pr.main() == 0
    assert (out / "ArcHitecture-core-v1.0.0-src.zip").is_file()
    assert not list(out.glob("*-win-x64-*.zip"))
    assert (out / "SHA256SUMS.txt").is_file() and (out / pr.MANIFEST).is_file()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--out-dir", str(out), "--verify"])
    assert pr.main() == 0
    assert "VERIFY OK" in capsys.readouterr().out


def test_package_verify_detects_tampered_archive(tmp_path, monkeypatch, capsys):
    repo = _fake_repo(tmp_path)
    out = tmp_path / "dist"
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--repo", str(repo), "--out-dir", str(out), "--src-only"])
    assert pr.main() == 0
    with open(out / "ArcHitecture-core-v1.0.0-src.zip", "ab") as f:
        f.write(b"tampered")
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--out-dir", str(out), "--verify"])
    assert pr.main() == 1
    assert "FAIL" in capsys.readouterr().out


def test_package_rejects_dummy_dll_in_build_dir(tmp_path, monkeypatch, capsys):
    repo = _fake_repo(tmp_path)
    build = tmp_path / "build"
    build.mkdir()
    (build / "dummy.dll").write_bytes(b"MZ not a real dll")
    out = tmp_path / "dist"
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--repo", str(repo), "--build-dir", str(build),
                                      "--out-dir", str(out)])
    assert pr.main() == 1
    assert "dll_count != 0" in capsys.readouterr().out
    assert not list(out.glob("*-win-x64-*.zip"))


# ---------------------------------------------------------------- Plan A (dual license) additions
def test_bundle_files_include_lgpl_distribution_files():
    for f in ("COPYING", "COPYING.LESSER", "NOTICE",
              "tools/make_draft_vocab.py", "docs/ARCHITECTURE.md", "docs/ARCHITECTURE.ja.md"):
        assert f in pr.BUNDLE_FILES
    assert pr.RELEASE_LICENSE == "LGPL-3.0-or-later AND MIT"


def test_binary_bundle_zip_includes_make_draft_vocab_and_architecture_docs(tmp_path, monkeypatch):
    import zipfile as _zf
    repo_root = Path(__file__).resolve().parents[1]
    build = tmp_path / "build"
    build.mkdir()
    for exe in pr.REQUIRED_BINARIES:
        (build / exe).write_bytes(b"MZ" + b"\x00" * 64)
    (build / "BUILD.json").write_text('{"version":"v1.6.0-test"}\n', encoding="utf-8")
    monkeypatch.setattr(pr.azd, "parse_pe_imports", lambda _p: ["KERNEL32.dll"])
    entries, _meta = pr.collect_bundle(repo_root, build)
    bundle_zip = tmp_path / f"ArcHitecture-core-v1.6.0-test-{pr.DEFAULT_TARGET_ARCH}.zip"
    pr.write_zip(bundle_zip, entries, exec_prefixes=("bin/",))
    with _zf.ZipFile(bundle_zip, "r") as zf:
        names = set(zf.namelist())
    for rel in (
        "tools/make_draft_vocab.py", "docs/ARCHITECTURE.md", "docs/ARCHITECTURE.ja.md",
        "bin/architec-mg.exe", "own/mg/__init__.py", "own/mg/mg_engine_ipc.py",
        "tools/calibrate_mg_cvec.py", "tools/import_mg_cvec_recipe.py", "tools/inspect_mg_gguf.py",
    ):
        assert rel in names, f"missing {rel} in binary bundle"


def test_allowed_public_handle_does_not_whitelist_local_paths(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    # built at runtime so this test file itself never contains a literal local path
    bad = "C:" + chr(92) + "Users" + chr(92) + "rakutuki" + chr(92) + "Desktop" + chr(92) + "secret"
    (repo / "a.py").write_text("# Origin: own (ArcHitecture)\nP = r'" + bad + "'\n", encoding="utf-8")
    (repo / "b.py").write_text("# Origin: own (ArcHitecture)\n# Author: rakutuki\n", encoding="utf-8")
    res = azd.audit(repo, None, [], skip_git_history=True, allowed_public_handles=["rakutuki"])
    g8 = res["gates"]["G8_zero_pii_secrets"]
    assert g8["status"] == "fail"
    assert {(f["file"], f["kind"]) for f in g8["findings"]} == {("a.py", "win_user_path")}


def test_allowed_public_handle_excluded_from_bare_word_pii(monkeypatch):
    monkeypatch.setenv("USERNAME", "rakutuki")
    monkeypatch.setenv("USER", "rakutuki")
    assert not any(k == "env_user" for k, _ in azd.load_dynamic_pii(None, ["RakUtuki"]))
    assert any(k == "env_user" for k, _ in azd.load_dynamic_pii(None, []))


def test_dual_license_gate_g4_requires_files(tmp_path):
    res = azd.audit(tmp_path, None, [], skip_git_history=True)
    g4 = res["gates"]["G4_dual_license_complete"]
    assert g4["status"] == "fail"
    assert {f["file"] for f in g4["findings"] if f["kind"] == "missing_license_file"} >= {
        "COPYING", "COPYING.LESSER", "LICENSE", "own/LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"}


# ---------------------------------------------------------------- Phase 29a: 4-shard & Unsloth UD-IQ4_XS normalization
def _make_q8_0_block(scale_f16, qs32):
    assert len(qs32) == 32
    return struct.pack("<e", scale_f16) + struct.pack("<32b", *qs32)


def _bf16_to_f32_list(raw):
    u16 = struct.unpack("<%dH" % (len(raw) // 2), raw)
    return [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in u16]


@pytest.mark.parametrize("use_numpy", [True, False])
def test_build_pack_four_shards_and_unsloth_normalization(tmp_path, monkeypatch, capsys, use_numpy):
    if use_numpy and bp._np is None:
        pytest.skip("numpy not installed")
    if not use_numpy:
        monkeypatch.setattr(bp, "_np", None)

    assert bp.block_geometry(29) == (256, 56)

    chars = _bytes_to_unicode()
    toks = [chars[b] for b in range(256)] + ["hello", "<|im_end|>"]
    kvs = [
        ("general.architecture", 8, "qwen4exp"),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "qwen2"),
        ("tokenizer.ggml.tokens", 9, (8, toks)),
        ("tokenizer.ggml.merges", 9, (8, [])),
        ("tokenizer.ggml.eos_token_id", 4, 257),
    ]

    # Shard 1: metadata + tokenizer only (0 tensors, matching Unsloth UD-IQ4_XS-00001-of-00004)
    s1 = tmp_path / "m-UD-IQ4_XS-00001-of-00004.gguf"
    s2 = tmp_path / "m-UD-IQ4_XS-00002-of-00004.gguf"
    s3 = tmp_path / "m-UD-IQ4_XS-00003-of-00004.gguf"
    s4 = tmp_path / "m-UD-IQ4_XS-00004-of-00004.gguf"

    conv_vals = [0.25, -0.5, 1.5, -2.25]
    gate_inp_vals = [1.0, -3.5, 0.125, 2.0]
    q8_qs = [i - 16 for i in range(32)]
    q8_blk = _make_q8_0_block(0.5, q8_qs)

    # Layer 0: IQ4_XS (23) gate/up + Q5_0 (6) down, cross-shard up on shard 3
    gate_l0 = exps_data(11, 136)   # IQ4_XS [256, 1, 3]
    up_l0 = exps_data(12, 136)
    down_l0 = exps_data(13, 22)    # Q5_0 [32, 1, 3]

    write_gguf(s1, kvs, [])
    write_gguf(s2, [("general.alignment", 4, 32)], [
        ("blk.1.ple_conv1d.weight", [4], 0, struct.pack("<4f", *conv_vals)),
        ("blk.0.ffn_gate_inp_shexp.weight", [4], 0, struct.pack("<4f", *gate_inp_vals)),
        ("blk.0.ffn_gate_inp.weight", [4, 1], 0, struct.pack("<4f", *gate_inp_vals)),
        ("blk.0.hc_attn_inject.weight", [4, 1], 0, struct.pack("<4f", *gate_inp_vals)),
        ("blk.0.ssm_alpha.weight", [4, 1], 0, struct.pack("<4f", *gate_inp_vals)),
        ("blk.0.hc_attn_down.weight", [32, 1], 8, q8_blk),
        ("output_hc_up.weight", [32, 1], 8, q8_blk),
        ("blk.1.ple_value.weight", [32, 1], 8, q8_blk),
        ("blk.1.ple_key.weight", [32, 1], 8, q8_blk),           # must remain native (kind=0)
        ("blk.0.ssm_conv1d.weight", [4, 1], 0, struct.pack("<4f", *conv_vals)),  # must remain F32 (kind=2)
        ("blk.0.ffn_gate_exps.weight", [256, 1, N_EXPERT], 23, b"".join(gate_l0)),
        ("blk.0.ffn_down_exps.weight", [32, 1, N_EXPERT], 6, b"".join(down_l0)),
    ])
    write_gguf(s3, [("general.alignment", 4, 32)], [
        ("blk.0.ffn_up_exps.weight", [256, 1, N_EXPERT], 23, b"".join(up_l0)),
    ])
    write_gguf(s4, [("general.alignment", 4, 32)], [
        ("per_layer_token_embd.weight", [32, 1], 20, rnd(44, 18)),
    ])

    out = tmp_path / ("pack_np" if use_numpy else "pack_py")
    assert bp.main(["pack", str(s1), str(s2), str(s3), str(s4), str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_shards"] == 4 and summary["n_layers"] == 1 and summary["n_expert"] == N_EXPERT

    rows = {}
    for ln in (out / "index.txt").read_text().splitlines()[2:]:
        f = ln.split()
        rows[f[0]] = [int(x) for x in f[1:]]
    dense = (out / "dense.bin").read_bytes()

    # ple_conv1d narrowed to F16 (kind=5, 8 bytes)
    rc = rows["blk.1.ple_conv1d.weight"]
    assert rc[1] == 5 and rc[3] == 8 and rc[5] == 8
    assert list(struct.unpack("<4e", dense[rc[4]:rc[4] + 8])) == pytest.approx(conv_vals, abs=1e-3)

    # F32 -> BF16 (kind=4, 8 bytes)
    for name in ("blk.0.ffn_gate_inp_shexp.weight", "blk.0.ffn_gate_inp.weight",
                 "blk.0.hc_attn_inject.weight", "blk.0.ssm_alpha.weight"):
        r = rows[name]
        assert r[1] == 4 and r[3] == 8 and r[5] == 8
        assert _bf16_to_f32_list(dense[r[4]:r[4] + 8]) == pytest.approx(gate_inp_vals, abs=1e-2)

    # Q8_0 -> BF16 (kind=4, 64 bytes)
    want_q8 = [0.5 * q for q in q8_qs]
    for name in ("blk.0.hc_attn_down.weight", "output_hc_up.weight", "blk.1.ple_value.weight"):
        r = rows[name]
        assert r[1] == 4 and r[3] == 64 and r[5] == 64
        assert _bf16_to_f32_list(dense[r[4]:r[4] + 64]) == pytest.approx(want_q8, abs=0.05)

    # ple_key (Q8_0) stays native (kind=0), ssm_conv1d stays F32 (kind=2)
    assert rows["blk.1.ple_key.weight"][1] == 0 and rows["blk.1.ple_key.weight"][5] == 0
    assert rows["blk.0.ssm_conv1d.weight"][1] == 2 and rows["blk.0.ssm_conv1d.weight"][5] == 16

    # Cross-shard experts bit-exact + native_experts.txt role shard names
    want_exp = b"".join(gate_l0[e] + up_l0[e] + down_l0[e] for e in range(N_EXPERT))
    assert (out / "experts.bin").read_bytes() == want_exp
    ne_line = (out / "native_experts.txt").read_text().splitlines()[1].split()
    assert [int(x) for x in ne_line[:5]] == [0, 23, 6, 0, 136 * 2 + 22]
    assert ne_line[8] == "m-UD-IQ4_XS-00002-of-00004.gguf,m-UD-IQ4_XS-00003-of-00004.gguf,m-UD-IQ4_XS-00002-of-00004.gguf"

    src_meta = json.loads((out / "experts.bin.src.json").read_text())
    assert len(src_meta["shards"]) == 4
    assert src_meta["shards"][-1]["name"] == "m-UD-IQ4_XS-00004-of-00004.gguf"


# ---------------------------------------------------------------- ArcHitecture-H additions
def test_package_target_arch_default_and_validation(tmp_path, monkeypatch, capsys):
    assert pr.DEFAULT_TARGET_ARCH == "win-x64-b70-b65-x86_64_v3"
    repo = _fake_repo(tmp_path)
    out = tmp_path / "dist"
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--repo", str(repo), "--out-dir", str(out),
                                      "--src-only", "--target-arch", "linux-evil"])
    assert pr.main() == 1
    assert "invalid --target-arch" in capsys.readouterr().out
    # a valid custom arch is accepted (source-only run does not create the bundle, but must not be rejected)
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--repo", str(repo), "--out-dir", str(out),
                                      "--src-only", "--target-arch", "win-x64-b70-zen5"])
    assert pr.main() == 0


def test_audit_avx512_isa_classifier_and_parsers():
    import audit_avx512_isa as aa  # noqa: E402
    # dumpbin format: AVX2 / AVX-VNNI (VEX) lines are clean, EVEX / zmm / mask lines are hits
    dumpbin = [
        "  0000000000000000: 48 83 EC 28        sub         rsp,28h",
        "  0000000000000004: C5 FC 10 04 0A     vmovups     ymm0,ymmword ptr [rdx+rcx]",
        "  000000000000000A: C4 E2 7D 50 C1     vpdpbusd    ymm0,ymm0,ymm1",
        "  0000000000000010: 62 B1 7C 48 10 04  vmovups     zmm0,zmmword ptr [rdx+r9]",
        "                    0A",
        "  0000000000000020: 62 F2 7D 28 50 C1  vpdpbusd    ymm0,ymm0,ymm1",
        "  0000000000000030: 62 F1 7C 29 10 C1  vmovups     ymm0 {k1}{z},ymm1",
    ]
    r = aa.scan_lines(dumpbin, "dumpbin")
    assert r["instructions"] == 6
    assert r["total"] == 3
    assert r["hits"]["zmm"] == 1 and r["hits"]["evex_bytes"] == 3 and r["hits"]["mask_regs"] >= 1 and r["hits"]["mask_syntax"] == 1
    # llvm-objdump format
    llvm = [
        "      10: 62 f1 7c 48 10 00            	vmovups	zmm0, zmmword ptr [rax]",
        "      16: c5 fc 28 c1                  	vmovaps	ymm0, ymm1",
        "      1a: 66 0f 6f 00                  	movdqa	xmm0, xmmword ptr [rax]",
    ]
    r = aa.scan_lines(llvm, "llvm")
    assert r["instructions"] == 3 and r["total"] == 1
    # plain AVX2 mnemonics that look AVX-512-ish are not hits
    for m in ("vcvtdq2ps", "vpmovzxbd", "vpmovmskb", "vextractf128", "vpsravd", "vpdpbusd", "vmovdqu"):
        assert not aa._RE_MNEMONIC.match(m), m
    for m in ("vcvtudq2ps", "vpmovqd", "vextractf32x4", "vmovdqu64", "kmovw", "vpternlogd"):
        assert aa._RE_MNEMONIC.match(m), m


def test_audit_avx512_isa_allow_list_names():
    import audit_avx512_isa as aa  # noqa: E402
    assert set(aa.ALLOWED_AVX512_OBJS) == {"expert.cpp.obj", "iq_avx512.cpp.obj", "tq_avx512.cpp.obj",
                                           "pinned_copy_avx512.cpp.obj", "vision_kernels_avx512.cpp.obj",
                                           "ds4_iq1s_avx512.cpp.obj", "m5_mxfp4_avx512.cpp.obj"}


def test_example_config_has_no_legacy_env_keys():
    p = Path(__file__).resolve().parents[1] / "config" / "architec.example.json"
    cfg = json.loads(p.read_text(encoding="utf-8-sig"))
    assert cfg["model_name"] == "architec-iq3-s"
    assert not [k for k in cfg["env"] if k.startswith("STRATA_")]
    assert len([k for k in cfg["env"] if k.startswith("ARCHI_")]) == 8


# ---------------------------------------------------------------- v1.3.0: 3-model onboarding
ALL_MODELS = ("ud-iq4-xs", "iq3-s", "gyro-m")


@pytest.mark.parametrize("name,want", [
    ("ud-iq4-xs", "ud-iq4-xs"), ("ud_iq4_xs", "ud-iq4-xs"), ("UD4XS", "ud-iq4-xs"),
    ("iq3-s", "iq3-s"), ("iq3_s", "iq3-s"), ("gsq-rco-iq3-s", "iq3-s"), ("gsq_rco_iq3_s", "iq3-s"),
    ("gyro-m", "gyro-m"), ("gyro_m", "gyro-m"), ("gyro-m-tq2-0", "gyro-m"), ("gyro_m_tq2_0", "gyro-m"),
    ("auto", "auto"), (" Auto ", "auto"),
])
def test_normalize_model_id(name, want):
    assert pm.normalize_model_id(name) == want


def test_normalize_model_id_invalid():
    for bad in ("nope", "", "xe-strata-iq3-s"):
        with pytest.raises(ValueError):
            pm.normalize_model_id(bad)


def test_resolve_auto_model():
    assert pm.resolve_auto_model(32.0) == "gyro-m"
    assert pm.resolve_auto_model(40.0) == "gyro-m"
    assert pm.resolve_auto_model(61.6) == "ud-iq4-xs"
    assert pm.resolve_auto_model(None) == "ud-iq4-xs"
    ram = pm.detect_total_ram_gib()
    assert ram is None or ram > 0


def test_paths_backward_compatible_default(tmp_path):
    p = pm.paths(str(tmp_path))
    for k in ("models", "shard1", "shard2", "mmproj_bf16", "mmproj_q8", "pack", "profile", "config",
              "model", "shards", "native_shard", "ple_shard"):
        assert k in p, k
    assert p["models"] == os.path.join(str(tmp_path), "data", "models")
    assert p["pack"].endswith(os.path.join("packs", "iq3_s"))
    assert p["profile"].endswith(os.path.join("data", "expert-profile.bin"))
    assert p["shards"] == [p["shard1"], p["shard2"]]
    assert p["native_shard"] == p["shard1"] and p["ple_shard"] == p["shard2"]


def test_paths_per_model(tmp_path):
    r = str(tmp_path)
    ud = pm.paths(r, "ud-iq4-xs")
    assert len(ud["shards"]) == 4 and ud["ple_shard"] == ud["shards"][3] == ud["shard4"]
    assert ud["native_shard"] == ud["shards"][0]
    assert os.path.dirname(ud["shards"][0]).endswith(os.path.join("data", "models", "ud_iq4_xs"))
    assert ud["pack"].endswith(os.path.join("packs", "ud_iq4_xs"))
    assert ud["profile"].endswith("expert-profile-ud-iq4-xs.bin")
    gy = pm.paths(r, "gyro-m")
    assert len(gy["shards"]) == 1 and gy["native_shard"] == gy["ple_shard"]
    assert os.path.dirname(gy["shards"][0]).endswith(os.path.join("data", "models", "gyro_m_tq2_0"))
    assert gy["pack"].endswith(os.path.join("packs", "gyro_m_tq2_0"))
    # shared vision weights
    for m in ALL_MODELS:
        q = pm.paths(r, m)
        assert q["mmproj_bf16"] == pm.paths(r)["mmproj_bf16"] and q["mmproj_q8"] == pm.paths(r)["mmproj_q8"]
        assert os.path.dirname(q["mmproj_q8"]).endswith(os.path.join("data", "models"))


def test_status_and_space_report_per_model(tmp_path):
    r = str(tmp_path)
    want = {"ud-iq4-xs": 4, "iq3-s": 2, "gyro-m": 1}
    for m, n in want.items():
        p, items, missing = pm.status(r, True, m)
        assert len(items) == n + 1 and len(missing) == n + 1
        assert [k for k, _, _ in items][-1] == "mmproj_bf16"
        p, items, missing = pm.status(r, False, m)
        assert len(items) == n
        free, dl, need = pm.space_report(r, missing, False, m)
        assert dl == sum(s for _, _, s in missing) and need > dl and free > 0
    assert pm.status(r, False, "ud-iq4-xs")[1][1][2] == 49604491008
    assert pm.status(r, False, "gyro-m")[1][0][2] == 91965774272
    assert pm.space_report(r, [], False, "ud-iq4-xs")[2] == 62 * pm.GIB
    assert pm.space_report(r, [], False, "gyro-m")[2] == 34 * pm.GIB


def _arg(cfg, flag):
    a = cfg["args"]
    return a[a.index(flag) + 1]


def test_make_config_all_models(tmp_path):
    r = str(tmp_path)
    ud = pm.make_config(r, True, "ud-iq4-xs")
    assert ud["model_name"] == "architec-ud-iq4-xs" and _arg(ud, "--max-context") == "262144"
    assert _arg(ud, "--native").endswith("00001-of-00004.gguf")
    assert _arg(ud, "--ple-gguf").endswith("00004-of-00004.gguf")
    assert _arg(ud, "--pack") == "data/packs/ud_iq4_xs"
    assert _arg(ud, "--expert-profile") == "data/expert-profile-ud-iq4-xs.bin"
    assert ud["expert_profile_save"] == "data/expert_profile_ud_iq4_xs_learned.bin"
    assert ud["conversation_save"] == "data/conversations-ud-iq4-xs"
    assert ud["vision"]["mmproj"] == "data/models/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"

    iq = pm.make_config(r, True, "iq3-s")
    assert iq == pm.make_config(r)  # default model is iq3-s
    assert iq["model_name"] == "architec-iq3-s" and _arg(iq, "--max-context") == "262144"
    assert _arg(iq, "--native").endswith("00001-of-00002.gguf")
    assert _arg(iq, "--ple-gguf").endswith("00002-of-00002.gguf")
    assert _arg(iq, "--native").startswith("data/models/Qwen3.8")
    assert iq["expert_profile_save"] == "data/expert_profile_learned.bin"
    assert iq["conversation_save"] == "data/conversations"
    assert "--conversation-cache-mib" not in iq["args"]

    gy = pm.make_config(r, True, "gyro-m")
    assert gy["model_name"] == "architec-gyro-m" and _arg(gy, "--max-context") == "131072"
    assert _arg(gy, "--native") == _arg(gy, "--ple-gguf") == "data/models/gyro_m_tq2_0/Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf"
    assert _arg(gy, "--conversation-cache-mib") == "512"
    assert gy["expert_profile_save"] == "data/expert_profile_gyro_m_learned.bin"
    assert gy["conversation_save"] == "data/conversations-gyro-m"
    assert gy["vision"]["model"] == _arg(gy, "--native")

    for cfg in (ud, iq, gy):
        raw = json.dumps(cfg)
        assert "xe-strata" not in raw.lower() and "STRATA_" not in raw
        assert not [k for k in cfg["env"] if k.startswith("STRATA_")]
        assert str(tmp_path) not in raw


def test_list_models_cli(capsys):
    assert pm.main(["--list-models"]) == 0
    out = capsys.readouterr().out
    for m in ALL_MODELS:
        assert m in out
    assert "auto on this host" in out


@pytest.mark.parametrize("model,name", [("ud-iq4-xs", "architec-ud-iq4-xs"), ("gyro-m", "architec-gyro-m"),
                                         ("GYRO_M", "architec-gyro-m"), ("auto", None)])
def test_write_config_only_model(tmp_path, capsys, model, name):
    assert pm.main(["--root", str(tmp_path), "--write-config-only", "--model", model]) == 0
    cfg = json.loads((tmp_path / "config" / "architec.json").read_text())
    assert cfg["model_name"] == (name or cfg["model_name"])
    assert cfg["model_name"] in {"architec-ud-iq4-xs", "architec-gyro-m"}
    assert not [k for k in cfg["env"] if k.startswith("STRATA_")]


def test_invalid_model_cli_exits(tmp_path):
    with pytest.raises(SystemExit):
        pm.main(["--root", str(tmp_path), "--model", "bogus"])


def test_check_only_per_model(tmp_path, capsys):
    assert pm.main(["--root", str(tmp_path), "--check-only", "--model", "gyro-m"]) == 1
    out = capsys.readouterr().out
    assert "shard1" in out and "shard2" not in out and "model: gyro-m" in out


def test_build_pack_accepts_shard_lists(tmp_path, shards):
    """build_pack(shards[0], out_dir=..., shards=[...]) works for 1 and 2 shards (4 is covered above)."""
    kvs = [("general.architecture", 8, "synthetic"), ("tokenizer.ggml.model", 8, "gpt2"),
           ("tokenizer.ggml.pre", 8, "qwen2"),
           ("tokenizer.ggml.tokens", 9, (8, shards["toks"])),
           ("tokenizer.ggml.merges", 9, (8, ["h e"])),
           ("tokenizer.ggml.eos_token_id", 4, 260)]

    single = tmp_path / "single.gguf"
    write_gguf(single, kvs, [
        ("blk.0.ffn_gate_exps.weight", [256, 2, N_EXPERT], 21, b"".join(shards["gate"])),
        ("blk.0.ffn_up_exps.weight", [256, 2, N_EXPERT], 21, b"".join(shards["up"])),
        ("blk.0.ffn_down_exps.weight", [32, 2, N_EXPERT], 20, b"".join(shards["down"])),
    ])
    one = bp.build_pack(str(single), out_dir=str(tmp_path / "p1"), shards=[str(single)])
    assert one["n_shards"] == 1
    want = b"".join(shards["gate"][e] + shards["up"][e] + shards["down"][e] for e in range(N_EXPERT))
    assert (tmp_path / "p1" / "experts.bin").read_bytes() == want
    two = bp.build_pack(str(shards["s1"]), out_dir=str(tmp_path / "p2"), shards=[str(shards["s1"]), str(shards["s2"])])
    assert two["n_shards"] == 2


# ---------------------------------------------------------------- Wave 2-C2: 4th model (qwen4-35b-a3b, ArcHitecture-F preview)
Q4 = "qwen4-35b-a3b"


@pytest.mark.parametrize("name", ["qwen4-35b-a3b", "qwen4_35b_a3b", "qwen4", "archi-f", "flash", "QWEN4", " Flash ",
                                  "ud-q4-k-xl", "ud_q4_k_xl", "qwen4-q4kxl", "UD-Q4-K-XL"])
def test_qwen4_aliases(name):
    assert pm.normalize_model_id(name) == Q4


def test_qwen4_catalog_entry():
    m = pm.MODEL_CATALOG[Q4]
    assert m["repo"] == "unsloth/Qwen4-35B-A3B-GGUF"
    assert [s for _, s in m["shards"]] == [24719106144, 21760487616]
    assert [r for r, _ in m["shards"]] == [
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"]
    assert m["pack_shards"] == [0] and m["models_subdir"] == m["pack"] == "qwen4_35b_a3b_ud_q4_k_xl"
    assert "UD-Q4_K_XL" in m["title"] and "engram-Q8_0" in m["title"]
    assert m["native"] == 0 and m["ple"] == 1 and m["max_context"] == 65536
    assert m["ram_gib"] == 32 and m["vram_gib"] == 10 and m["pack_estimate"] == 23 * pm.GIB
    assert m["extra_args"] == ["--conversation-cache-mib", "512"]
    assert m["engine_family"] == "qwen4-35b-a3b" and not m.get("download_only_preview")
    assert (m["n_layers"], m["n_expert"]) == (40, 256)
    assert (m["mmproj_repo"], m["mmproj_rel"], m["mmproj_size"], m["mmproj_q8_name"]) == (
        "unsloth/Qwen4-35B-A3B-GGUF", "mmproj-BF16.gguf", 902822144, "mmproj-Qwen4-35B-A3B-Q8_0.gguf")
    for k, v in pm.MODEL_CATALOG.items():
        assert "vram_gib" in v and "engine_family" in v
        if k in (Q4, "qwen4-35b-a3b-iq4-xs"):
            assert v["engine_family"] == "qwen4-35b-a3b" and not v.get("download_only_preview")
        elif k == "m5-nano":
            assert v["engine_family"] == "mistral5" and not v.get("download_only_preview")
            assert v.get("vision_supported") is False and v.get("direct_gguf") is True
        else:
            assert v["engine_family"] == "qwen3.8-flash-next" and not v.get("download_only_preview")
            assert "mmproj_rel" not in v  # keep the shared MMPROJ_REL / MMPROJ_Q8_NAME


def test_auto_contract_unchanged_with_4th_model():
    assert pm.resolve_auto_model(40.0) == "gyro-m"
    assert pm.resolve_auto_model(40.1) == "ud-iq4-xs"
    assert pm.resolve_auto_model(None) == "ud-iq4-xs"
    assert pm.normalize_model_id("auto") == "auto"


def test_qwen4_paths_own_mmproj_no_collision(tmp_path):
    r = str(tmp_path)
    q = pm.paths(r, Q4)
    mdir = os.path.join(r, "data", "models", "qwen4_35b_a3b_ud_q4_k_xl")
    assert q["models"] == mdir and q["shards"] == [q["shard1"], q["shard2"]]
    assert os.path.basename(q["shard1"]) == "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    assert q["mmproj_bf16"] == os.path.join(mdir, "mmproj-BF16.gguf")
    assert q["mmproj_q8"] == os.path.join(mdir, "mmproj-Qwen4-35B-A3B-Q8_0.gguf")
    assert q["pack"].endswith(os.path.join("packs", "qwen4_35b_a3b_ud_q4_k_xl"))
    assert q["profile"].endswith("expert-profile-qwen4-35b-a3b.bin")
    shared = pm.paths(r, "iq3-s")
    for m in ALL_MODELS:
        o = pm.paths(r, m)
        assert o["mmproj_bf16"] == shared["mmproj_bf16"] and o["mmproj_q8"] == shared["mmproj_q8"]
        assert o["mmproj_bf16"] != q["mmproj_bf16"] and o["mmproj_q8"] != q["mmproj_q8"]


def test_qwen4_status_and_space(tmp_path):
    r = str(tmp_path)
    p, items, missing = pm.status(r, True, Q4)
    assert [(k, s) for k, _, s in items] == [("shard1", 24719106144), ("shard2", 21760487616),
                                              ("mmproj_bf16", 902822144)]
    assert len(missing) == 3
    free, dl, need = pm.space_report(r, missing, True, Q4)
    assert dl == 24719106144 + 21760487616 + 902822144
    assert need == dl + 23 * pm.GIB + 902822144 // 2 and free > 0
    assert len(pm.status(r, False, Q4)[1]) == 2


def test_qwen4_make_config(tmp_path):
    r = str(tmp_path)
    cfg = pm.make_config(r, True, Q4)
    assert cfg["model_name"] == "architec-qwen4-35b-a3b" and _arg(cfg, "--max-context") == "65536"
    assert _arg(cfg, "--pack") == "data/packs/qwen4_35b_a3b_ud_q4_k_xl"
    assert _arg(cfg, "--native").endswith("qwen4_35b_a3b_ud_q4_k_xl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    assert _arg(cfg, "--ple-gguf").endswith("qwen4_35b_a3b_ud_q4_k_xl/Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    assert _arg(cfg, "--expert-profile") == "data/expert-profile-qwen4-35b-a3b.bin"
    assert _arg(cfg, "--conversation-cache-mib") == "512"
    assert cfg["expert_profile_save"] == "data/expert_profile_qwen4_35b_a3b_learned.bin"
    assert cfg["conversation_save"] == "data/conversations-qwen4-35b-a3b"
    assert cfg["exe"] == "build/architec-q4.exe"
    assert cfg["vision"]["mmproj"] == "data/models/qwen4_35b_a3b_ud_q4_k_xl/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
    assert cfg["vision"]["model"] == _arg(cfg, "--native")
    assert pm.make_config(r, False, Q4).get("vision") is None
    assert str(tmp_path) not in json.dumps(cfg)
    # existing models keep the Qwen3.8 engine
    assert pm.make_config(r, True, "gyro-m")["exe"] == "build/architec.exe"


def test_find_q4_engine(tmp_path):
    assert pm.find_q4_engine(str(tmp_path)) == "build/architec-q4.exe"
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "architec-q4.exe").write_bytes(b"")
    assert pm.find_q4_engine(str(tmp_path)) == "bin/architec-q4.exe"
    assert pm.make_config(str(tmp_path), True, Q4)["exe"] == "bin/architec-q4.exe"


def test_qwen4_write_config_only_and_list_and_check(tmp_path, capsys):
    assert pm.main(["--root", str(tmp_path), "--write-config-only", "--model", "archi-f"]) == 0
    cfg = json.loads((tmp_path / "config" / "architec.json").read_text())
    assert cfg["model_name"] == "architec-qwen4-35b-a3b" and cfg["exe"] == "build/architec-q4.exe"
    capsys.readouterr()
    assert pm.main(["--list-models"]) == 0
    out = capsys.readouterr().out
    assert Q4 in out and "preview" not in out
    for m in ALL_MODELS:
        assert m in out
    assert pm.main(["--root", str(tmp_path), "--check-only", "--model", "qwen4"]) == 1
    out = capsys.readouterr().out
    assert "model: qwen4-35b-a3b" in out and "shard2" in out and "mmproj_bf16" in out and "MISSING" in out


def test_qwen4_full_onboarding_main(tmp_path, monkeypatch, capsys):
    """All files present (--skip-download): the pack, profile (40 x 256), mmproj and config steps all run."""
    monkeypatch.setattr(pm, "_present", lambda path, size: True)  # no 20 GB files
    import build_pack
    calls = {}
    monkeypatch.setattr(build_pack, "build_pack", lambda *a, **k: calls.setdefault("pack", k) and {"ok": 1})
    monkeypatch.setattr(build_pack, "write_initial_expert_profile",
                        lambda path, n_layers=48, n_expert=512: calls.setdefault("profile", (n_layers, n_expert)))
    monkeypatch.setattr(build_pack, "convert_mmproj_to_q8_0", lambda s_, d_: calls.setdefault("mmproj", (s_, d_)) and {})
    assert pm.main(["--root", str(tmp_path), "--skip-download", "--model", Q4]) == 0
    assert calls["profile"] == (40, 256) and len(calls["pack"]["shards"]) == 1 and calls["pack"]["shards"][0].endswith("UD-Q4_K_XL-00001-of-00002.gguf")
    assert calls["mmproj"][1].endswith("mmproj-Qwen4-35B-A3B-Q8_0.gguf")
    assert (tmp_path / "config" / "architec.json").is_file()
    assert "Wave 3b" not in capsys.readouterr().out
    # missing file with --skip-download is still an error
    monkeypatch.setattr(pm, "_present", lambda path, size: "mmproj" not in path)
    assert pm.main(["--root", str(tmp_path), "--skip-download", "--model", Q4]) == 2


def test_qwen4_download_job_list(tmp_path, monkeypatch, capsys):
    jobs = []
    monkeypatch.setattr(pm, "download", lambda url, dest, size, token=None, log=print: jobs.append((url, dest, size)))
    monkeypatch.setattr(pm, "space_report", lambda *a, **k: (10 ** 15, 1, 2))
    import build_pack
    monkeypatch.setattr(build_pack, "build_pack", lambda *a, **k: {})
    monkeypatch.setattr(build_pack, "write_initial_expert_profile", lambda *a, **k: 0)
    monkeypatch.setattr(build_pack, "convert_mmproj_to_q8_0", lambda *a, **k: {})
    assert pm.main(["--root", str(tmp_path), "--model", Q4]) == 0
    assert [u for u, _, _ in jobs] == [
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf"]
    assert [s for _, _, s in jobs] == [24719106144, 21760487616, 902822144]
    assert jobs[2][1].endswith(os.path.join("qwen4_35b_a3b_ud_q4_k_xl", "mmproj-BF16.gguf"))
    assert "Wave 3b" not in capsys.readouterr().out


def test_qwen4_insufficient_space_refuses(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pm, "space_report", lambda *a, **k: (1, 100, 200))
    monkeypatch.setattr(pm, "download", lambda *a, **k: pytest.fail("must not download"))
    assert pm.main(["--root", str(tmp_path), "--model", Q4]) == 2


@pytest.mark.parametrize("tty", [False, True])
def test_download_progress_lines(tmp_path, monkeypatch, tty):
    payload = rnd(7, 3000)

    class Resp:
        def __init__(self):
            self.pos = 0

        def read(self, n):
            b = payload[self.pos:self.pos + 1000]
            self.pos += len(b)
            return b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    clock = {"t": 1000.0}

    def fake_time():
        clock["t"] += 1.5  # >= 1 s between reads -> one progress line per chunk
        return clock["t"]

    monkeypatch.setattr(pm.urllib.request, "urlopen", lambda req, timeout=0: Resp())
    monkeypatch.setattr(pm.time, "time", fake_time)
    monkeypatch.setattr(pm, "_stdout_isatty", lambda: tty)
    lines = []
    pm.download("https://example.invalid/x", str(tmp_path / "y.gguf"), len(payload), log=lines.append)
    import re
    rx = re.compile(r"^\r?\[DL (\d+)%\] y\.gguf [0-9.]+/[0-9.]+ GiB [0-9.]+ MB/s$")
    prog = [l for l in lines if l.lstrip("\r").startswith("[DL") and "done:" not in l]
    assert len(prog) >= 3 and all(rx.match(l) for l in prog)
    assert all(l.startswith("\r") == tty for l in prog)
    pcts = [int(rx.match(l).group(1)) for l in prog]
    assert pcts == sorted(pcts) and pcts[-1] == 100
    assert lines[-1] == "[DL 100%] done: y.gguf"


def test_package_requires_ds4_quant_pure_cpu_tool():
    assert "architec-ds4-quant.exe" in pr.REQUIRED_BINARIES
    assert "architec-ds4-quant.exe" in pr.PE_CHECKED
    assert "architec-m5.exe" in pr.REQUIRED_BINARIES
    assert "architec-m5.exe" in pr.PE_CHECKED
    assert "architec-mg.exe" in pr.REQUIRED_BINARIES
    assert "architec-mg.exe" in pr.PE_CHECKED
    assert "assets/m5-expert-profile-factory.json" in pr.BUNDLE_FILES
    for ex_cfg in (
        "config/architec.example.json",
        "config/architec-x.example.json",
        "config/architec-m5.example.json",
        "config/architec-mg.example.json",
        "config/architec-258v-s-24gb.example.json",
        "config/architec-258v-mg-iq3xxs.example.json",
    ):
        assert ex_cfg in pr.BUNDLE_FILES
    for mg_tool in (
        "tools/calibrate_mg_cvec.py",
        "tools/import_mg_cvec_recipe.py",
        "tools/inspect_mg_gguf.py",
        "tools/calibrate_ds4_ja_profile.py",
    ):
        assert mg_tool in pr.BUNDLE_FILES
    m5_cfg = pm.make_config(str(Path(__file__).resolve().parent.parent), True, "m5-nano")
    assert m5_cfg["protocol"] == "mistral5"
    assert "vision" not in m5_cfg
    assert m5_cfg["lang_guard"] == {"enabled": False, "mode": "off"}
    assert "--trunk-precision" in m5_cfg["args"] and "fp8" in m5_cfg["args"]
    assert "--vram-min-free-mib" in m5_cfg["args"] and "1250" in m5_cfg["args"]
    assert "--prefill-chunk" in m5_cfg["args"] and "512" in m5_cfg["args"]
    assert m5_cfg["ready_timeout_s"] == 900


def test_collect_bundle_rejects_gpu_dll_in_ds4_quant(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    build = tmp_path / "build"
    build.mkdir()
    for exe in pr.REQUIRED_BINARIES:
        (build / exe).write_bytes(b"MZ" + b"\x00" * 64)
    (build / "BUILD.json").write_text('{"version":"v1.12.0-test"}\n', encoding="utf-8")

    def _imports(p):
        return ["KERNEL32.dll", "sycl8.dll"] if "ds4-quant" in Path(p).name else ["KERNEL32.dll"]

    monkeypatch.setattr(pr.azd, "parse_pe_imports", _imports)
    with pytest.raises(pr.ReleaseError, match="architec-ds4-quant.exe imports forbidden GPU DLL"):
        pr.collect_bundle(repo_root, build)


def test_package_requires_q4_engine_and_rejects_gguf(tmp_path, monkeypatch, capsys):
    assert "architec-q4.exe" in pr.REQUIRED_BINARIES
    assert "architec-q4.exe" in pr.PE_CHECKED
    repo = _fake_repo(tmp_path)
    (repo / "stray.gguf").write_bytes(b"GGUF")
    out = tmp_path / "dist"
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--repo", str(repo), "--out-dir", str(out), "--src-only", "--version", "v1.3.0"])
    assert pr.main() == 1
    assert "gguf file in archive" in capsys.readouterr().out


# ---------------------------------------------------------------- Wave 5a (P1-1): .safetensors / .gguf_file triple gate
@pytest.mark.parametrize("fname,expected_err", [
    ("loop_sidecar.safetensors", "safetensors file in archive"),
    ("engram-Q8_0.gguf_file", "gguf file in archive"),
])
def test_safetensors_and_gguf_file_triple_gate(tmp_path, monkeypatch, capsys, fname, expected_err):
    # Gate 1: .gitignore blocks both patterns
    gi = (Path(ROOT) / ".gitignore").read_text(encoding="utf-8")
    assert "*.safetensors" in gi and "*.gguf_file" in gi

    # Gate 2: audit_zero_deps treats both as binary and fails G19
    repo = _fake_repo(tmp_path)
    weight = repo / fname
    weight.write_bytes(b"WEIGHT_BYTES_NO_NULL")
    assert azd.is_binary(weight)
    res = azd.audit(repo, None, [], skip_git_history=True)
    g19 = res["gates"]["G19_excluded_files_absent"]
    assert g19["status"] == "fail"
    assert any(f["file"] == fname and f["kind"] == "excluded_file" for f in g19["findings"])

    # Gate 3: package_release refuses to ship either extension in archives
    out = tmp_path / "dist"
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--repo", str(repo), "--out-dir", str(out), "--src-only", "--version", "v1.4.0"])
    assert pr.main() == 1
    assert expected_err in capsys.readouterr().out

    # Clean tree passes with safetensors_count=0 in manifest and verify output
    weight.unlink()
    out_clean = tmp_path / "dist_clean"
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--repo", str(repo), "--out-dir", str(out_clean), "--src-only", "--version", "v1.4.0"])
    assert pr.main() == 0
    out_txt = capsys.readouterr().out
    assert "safetensors_count=0" in out_txt
    manifest = json.loads((out_clean / pr.MANIFEST).read_text(encoding="utf-8"))
    assert manifest["dll_count"] == 0 and manifest["gguf_count"] == 0 and manifest["safetensors_count"] == 0
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--out-dir", str(out_clean), "--verify"])
    assert pr.main() == 0
    assert "safetensors_count=0" in capsys.readouterr().out


# ---------------------------------------------------------------- Wave 5a: Intel Arc B / Arc Pro B virtual GPU presets
@pytest.mark.parametrize("alias,canon,budget,batch", [
    ("b570", "b570-10gb", 9728, "0"),
    ("12gb", "b580-12gb", 11520, "0"),
    ("pro-b50", "pro-b50-16gb", 15360, "0"),
    ("pro-b60-24gb", "pro-b60-24gb", 23552, "0"),
    ("b65", "pro-b65-32gb", None, "auto"),
    ("pro-b70-32gb", "pro-b70-32gb", None, "auto"),
])
def test_arc_b_gpu_presets_and_vram_auto(tmp_path, capsys, alias, canon, budget, batch):
    assert pm.normalize_gpu_preset(alias) == canon
    # VRAM-aware auto selection preserves legacy 1-arg behavior while choosing qwen4-35b-a3b on <28 GiB VRAM
    assert pm.resolve_auto_model(64.0, vram_gib=10) == "qwen4-35b-a3b"
    assert pm.resolve_auto_model(64.0, vram_gib=24) == "qwen4-35b-a3b"
    assert pm.resolve_auto_model(64.0, vram_gib=32) == "ud-iq4-xs"
    assert pm.resolve_auto_model(32.0, vram_gib=32) == "gyro-m"
    assert pm.resolve_auto_model(64.0) == "ud-iq4-xs"

    cfg = pm.make_config(str(tmp_path), True, "qwen4-35b-a3b", gpu_preset=alias)
    assert _arg(cfg, "--ple-io") == "direct"
    assert _arg(cfg, "--mtp") == "auto"
    assert _arg(cfg, "--batch") == batch
    assert _arg(cfg, "--spec") == "5"
    if budget is not None:
        assert _arg(cfg, "--vram-budget-mib") == str(budget)
    else:
        assert "--vram-budget-mib" not in cfg["args"]

    assert pm.main(["--list-gpu-presets"]) == 0
    out = capsys.readouterr().out
    assert "b570-10gb" in out and "pro-b70-32gb" in out and "arc-140v-uma-32gb" in out


def test_wave6_uma_preset_and_draft_vocab_tool(tmp_path, monkeypatch):
    # Wave 6 Stage S1-3 + P1-2: Core Ultra 200V / Arc 140V 32GB UMA preset & qwen4-35b-a3b-iq4-xs catalog
    for al in ("arc-140v-uma-32gb", "arc-140v", "140v", "258v", "small"):
        assert pm.normalize_gpu_preset(al) == "arc-140v-uma-32gb"
    for mal in ("qwen4-35b-a3b-iq4-xs", "qwen4_35b_a3b_iq4_xs", "qwen4-iq4-xs", "qwen4-small", "archi-small"):
        assert pm.normalize_model_id(mal) == "qwen4-35b-a3b-iq4-xs"
    sp = pm.MODEL_CATALOG["qwen4-35b-a3b-iq4-xs"]
    assert sp["shards"] == [
        ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464),
        ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240),
    ]
    assert sp["pack_shards"] == [0] and sp["native"] == 0 and sp["ple"] == 1
    assert sp["max_context"] == 32768 and sp["engine_family"] == "qwen4-35b-a3b"
    assert pm.GPU_PRESETS["arc-140v-uma-32gb"]["recommended_model"] == "qwen4-35b-a3b-iq4-xs"
    assert pm.normalize_model_id_strict(None, gpu_preset="arc-140v-uma-32gb") == "qwen4-35b-a3b-iq4-xs"
    assert pm.normalize_model_id_strict("auto", gpu_preset="arc-140v-uma-32gb") == "qwen4-35b-a3b-iq4-xs"
    assert pm.normalize_model_id_strict("qwen4-35b-a3b", gpu_preset="arc-140v-uma-32gb") == "qwen4-35b-a3b"

    dv_file = tmp_path / "data" / "draft_vocab_ja_32768.bin"
    dv_file.parent.mkdir(parents=True, exist_ok=True)
    dv_file.write_bytes(b"\x00" * 16)
    cfg = pm.make_config(str(tmp_path), True, "auto", gpu_preset="arc-140v-uma-32gb", draft_vocab=str(dv_file))
    assert cfg["model_name"] == "architec-qwen4-35b-a3b-small"
    assert _arg(cfg, "--pack") == "data/packs/qwen4_35b_a3b_ud_iq4_xs"
    assert _arg(cfg, "--ple-io") == "direct"
    assert _arg(cfg, "--mtp") == "auto"
    assert _arg(cfg, "--batch") == "0"
    assert _arg(cfg, "--spec") == "4"
    assert _arg(cfg, "--pcie-frac") == "1.00"
    assert _arg(cfg, "--max-context") == "32768"
    assert "--vram-budget-mib" not in cfg["args"]
    assert _arg(cfg, "--draft-vocab") == "data/draft_vocab_ja_32768.bin"

    # CLI --gpu-preset without --model selects preset's recommended_model; explicit --model wins
    assert pm.main(["--root", str(tmp_path), "--gpu-preset", "arc-140v-uma-32gb", "--write-config-only"]) == 0
    cfg_p = json.loads((tmp_path / "config" / "architec.json").read_text(encoding="utf-8"))
    assert cfg_p["model_name"] == "architec-qwen4-35b-a3b-small"
    assert pm.main(["--root", str(tmp_path), "--gpu-preset", "arc-140v-uma-32gb", "--model", "qwen4-35b-a3b", "--write-config-only"]) == 0
    cfg_exp = json.loads((tmp_path / "config" / "architec.json").read_text(encoding="utf-8"))
    assert cfg_exp["model_name"] == "architec-qwen4-35b-a3b"

    # Synthetic GGUF test for tools/make_draft_vocab.py (stdlib only, JA kana/JIS protection)
    import importlib.util, struct as _st
    mdv_path = Path(__file__).resolve().parents[1] / "tools" / "make_draft_vocab.py"
    spec = importlib.util.spec_from_file_location("make_draft_vocab", mdv_path)
    mdv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mdv)

    toks = ["!", "a", "def", "class", "あ", "い", "カ", "。", "日", "本", "語", "高速", "<|im_end|>"] + [
        f"tok{i}" for i in range(40)
    ]
    ttypes = [1] * len(toks)
    ttypes[12] = 3  # special token
    gguf_p = tmp_path / "synth.gguf"
    with gguf_p.open("wb") as f:
        f.write(b"GGUF")
        f.write(_st.pack("<IQQ", 3, 0, 2))
        # KV 1: tokenizer.ggml.tokens (array of strings)
        k1 = b"tokenizer.ggml.tokens"
        f.write(_st.pack("<Q", len(k1)) + k1 + _st.pack("<IIQ", 9, 8, len(toks)))
        for t in toks:
            tb = t.encode("utf-8")
            f.write(_st.pack("<Q", len(tb)) + tb)
        # KV 2: tokenizer.ggml.token_type (array of int32)
        k2 = b"tokenizer.ggml.token_type"
        f.write(_st.pack("<Q", len(k2)) + k2 + _st.pack("<IIQ", 9, 5, len(ttypes)))
        f.write(_st.pack(f"<{len(ttypes)}i", *ttypes))

    out_bin = tmp_path / "dv.bin"
    stats_json = tmp_path / "dv.json"
    assert mdv.main(["--gguf", str(gguf_p), "--out", str(out_bin), "--size", "20", "--stats-json", str(stats_json)]) == 0
    raw = out_bin.read_bytes()
    assert len(raw) == 20 * 4
    ids = list(_st.unpack("<20i", raw))
    assert ids == sorted(set(ids))
    # Special token (12), JA kana (4,5,6,7), and JIS single kanji (8,9,10) must all be preserved
    for must_id in (4, 5, 6, 7, 8, 9, 10, 12):
        assert must_id in ids

    # Wave 6.5 Step B: --calib-jsonl boosts calibrated code/JA tokens while preserving pinned tokens
    calib_p = tmp_path / "calib.jsonl"
    calib_p.write_text('{"text": "def class \u691c\u8a3c tok37 tok37 tok37"}\n', encoding="utf-8")
    out_bin_c = tmp_path / "dv_calib.bin"
    assert mdv.main([
        "--gguf", str(gguf_p), "--out", str(out_bin_c), "--size", "16",
        "--calib-jsonl", str(calib_p),
    ]) == 0
    ids_c = list(_st.unpack("<16i", out_bin_c.read_bytes()))
    for must_id in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 + 37):
        assert must_id in ids_c

    # P1-2: Full UMA prepare auto-generates data/draft_vocab_ja_32768.bin and wires --draft-vocab (unless --draft-vocab off)
    uma_root = tmp_path / "uma_full"
    dv_calls = []
    monkeypatch.setattr(pm, "download", lambda *a, **k: None)
    monkeypatch.setattr(pm, "space_report", lambda *a, **k: (10 ** 15, 0, 0))
    import build_pack
    monkeypatch.setattr(build_pack, "build_pack", lambda *a, **k: {})
    monkeypatch.setattr(build_pack, "write_initial_expert_profile", lambda *a, **k: 0)
    monkeypatch.setattr(build_pack, "convert_mmproj_to_q8_0", lambda *a, **k: {})
    import make_draft_vocab as mdv_mod
    def fake_mdv_main(argv=None):
        dv_calls.append(list(argv or []))
        out_idx = argv.index("--out") + 1
        Path(argv[out_idx]).parent.mkdir(parents=True, exist_ok=True)
        Path(argv[out_idx]).write_bytes(b"\x00" * 16)
        return 0
    monkeypatch.setattr(mdv_mod, "main", fake_mdv_main)
    assert pm.main(["--root", str(uma_root), "--gpu-preset", "arc-140v-uma-32gb", "--no-vision"]) == 0
    assert len(dv_calls) == 1 and "--size" in dv_calls[0] and "32768" in dv_calls[0]
    cfg_auto = json.loads((uma_root / "config" / "architec.json").read_text(encoding="utf-8"))
    assert _arg(cfg_auto, "--draft-vocab") == "data/draft_vocab_ja_32768.bin"

    dv_calls.clear()
    assert pm.main(["--root", str(uma_root), "--gpu-preset", "arc-140v-uma-32gb", "--no-vision", "--draft-vocab", "off"]) == 0
    assert dv_calls == []
    cfg_off = json.loads((uma_root / "config" / "architec.json").read_text(encoding="utf-8"))
    assert _arg(cfg_off, "--draft-vocab") == "off"


# ---------------------------------------------------------------- Wave 5b: Adaptive Looped sidecar (--loop-adapter)
LOOP_SIZES = [24908232, 763]


def test_loop_adapter_paths_only_for_qwen4(tmp_path):
    r = str(tmp_path)
    p = pm.paths(r, Q4)
    assert p["loop_adapter"] == os.path.join(p["models"], "loop_sidecar.safetensors")
    assert p["loop_adapter_json"] == os.path.join(p["models"], "loop_sidecar.json")
    for m in ALL_MODELS:
        if m != Q4:
            assert "loop_adapter" not in pm.paths(r, m)
    spec = pm.MODEL_CATALOG[Q4]
    assert spec["loop_adapter_repo"] == "rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B"
    assert [s for _, s in spec["loop_adapter_files"]] == LOOP_SIZES


def test_loop_adapter_status_and_space(tmp_path):
    r = str(tmp_path)
    _, items0, missing0 = pm.status(r, True, Q4)
    _, items1, missing1 = pm.status(r, True, Q4, loop_adapter=True)
    assert len(items0) == 3 and len(items1) == 5  # default stays 3 items
    assert [(k, s) for k, _, s in items1[3:]] == [("loop_adapter", LOOP_SIZES[0]), ("loop_adapter_json", LOOP_SIZES[1])]
    _, dl0, need0 = pm.space_report(r, missing0, True, Q4)
    _, dl1, need1 = pm.space_report(r, missing1, True, Q4, loop_adapter=True)
    assert dl1 - dl0 == sum(LOOP_SIZES) and need1 - need0 == sum(LOOP_SIZES)
    # sidecar counted even if `missing` was computed without it; present files are not counted twice
    assert pm.space_report(r, missing0, True, Q4, loop_adapter=True)[1] == dl1
    assert not any("safetensors" in n for n in os.listdir(r))


def test_loop_adapter_status_present_in_tmp(tmp_path):
    r = str(tmp_path)
    p = pm.paths(r, Q4)
    os.makedirs(p["models"])
    for key, size in (("loop_adapter", LOOP_SIZES[0]), ("loop_adapter_json", LOOP_SIZES[1])):
        with open(p[key], "wb") as f:  # sparse-ish: truncate to the exact expected size
            f.truncate(size)
    _, _, missing = pm.status(r, False, Q4, loop_adapter=True)
    assert [k for k, _, _ in missing] == ["shard1", "shard2"]


def test_loop_adapter_make_config(tmp_path):
    r = str(tmp_path)
    off = pm.make_config(r, True, Q4)
    assert "--loop-adapter" not in off["args"] and "--loop-mode" not in off["args"]
    on = pm.make_config(r, True, Q4, loop_adapter=True)
    assert _arg(on, "--loop-adapter") == "data/models/qwen4_35b_a3b_ud_q4_k_xl/loop_sidecar.safetensors"
    assert _arg(on, "--loop-mode") == "auto"
    assert str(tmp_path) not in json.dumps(on)
    # non-Qwen4 models never emit the flags, even if requested
    assert "--loop-adapter" not in pm.make_config(r, True, "gyro-m", loop_adapter=True)["args"]
    path = pm.write_config(r, True, Q4, loop_adapter=True)
    assert "--loop-adapter" in json.loads(Path(path).read_text())["args"]


def test_loop_adapter_cli_skip_download_flow(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pm, "_present", lambda path, size: True)
    import build_pack
    monkeypatch.setattr(build_pack, "build_pack", lambda *a, **k: {})
    monkeypatch.setattr(build_pack, "write_initial_expert_profile", lambda *a, **k: 0)
    monkeypatch.setattr(build_pack, "convert_mmproj_to_q8_0", lambda *a, **k: {})
    assert pm.main(["--root", str(tmp_path), "--skip-download", "--model", Q4, "--loop-adapter"]) == 0
    out = capsys.readouterr().out
    assert "loop_adapter" in out
    cfg = json.loads((tmp_path / "config" / "architec.json").read_text())
    assert _arg(cfg, "--loop-mode") == "auto"
    # without the flag the config stays loop-free
    assert pm.main(["--root", str(tmp_path), "--skip-download", "--model", Q4]) == 0
    cfg = json.loads((tmp_path / "config" / "architec.json").read_text())
    assert "--loop-adapter" not in cfg["args"]
    # missing sidecar with --skip-download is an error only when requested
    monkeypatch.setattr(pm, "_present", lambda path, size: "loop_sidecar" not in path)
    assert pm.main(["--root", str(tmp_path), "--skip-download", "--model", Q4]) == 0
    assert pm.main(["--root", str(tmp_path), "--skip-download", "--model", Q4, "--loop-adapter"]) == 2
    assert not list(tmp_path.rglob("*.safetensors"))


def test_loop_adapter_cli_download_jobs_and_non_qwen4_ignored(tmp_path, monkeypatch, capsys):
    jobs = []
    monkeypatch.setattr(pm, "download", lambda url, dest, size, token=None, log=print: jobs.append((url, dest, size)))
    monkeypatch.setattr(pm, "space_report", lambda *a, **k: (10 ** 15, 1, 2))
    import build_pack
    monkeypatch.setattr(build_pack, "build_pack", lambda *a, **k: {})
    monkeypatch.setattr(build_pack, "write_initial_expert_profile", lambda *a, **k: 0)
    monkeypatch.setattr(build_pack, "convert_mmproj_to_q8_0", lambda *a, **k: {})
    assert pm.main(["--root", str(tmp_path), "--model", Q4, "--loop-adapter"]) == 0
    assert [u for u, _, _ in jobs[3:]] == [
        "https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B/resolve/main/loop_sidecar.safetensors",
        "https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B/resolve/main/loop_sidecar.json"]
    assert [s for _, _, s in jobs[3:]] == LOOP_SIZES
    # non-Qwen4: note + ignored, no sidecar job and no flags in the config
    jobs.clear()
    capsys.readouterr()
    assert pm.main(["--root", str(tmp_path), "--model", "gyro-m", "--loop-adapter"]) == 0
    assert "only available for qwen4-35b-a3b" in capsys.readouterr().out
    assert not any("loop_sidecar" in u for u, _, _ in jobs)
    cfg = json.loads((tmp_path / "config" / "architec.json").read_text())
    assert "--loop-adapter" not in cfg["args"]


# ---------------------------------------------------------------- v1.5.0 RC3: Win32 launcher icon check (zlib-independent)
def _repack_ico_with_pngs(pngs_by_size, sizes=(16, 32, 48, 256)):
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = bytearray()
    payload = bytearray()
    for s in sizes:
        data = pngs_by_size[s]
        dim = 0 if s >= 256 else s
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        payload += data
        offset += len(data)
    return header + bytes(entries) + bytes(payload)


def _encode_png_from_raw(size, raw_scanlines, level):
    import zlib
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_scanlines, level=level)) + chunk(b"IEND", b"")


def test_launcher_icon_check_passes_and_is_zlib_independent(tmp_path, capsys):
    import generate_launcher_icon as gli  # noqa: E402
    ico_path = Path(ROOT) / "own" / "launcher" / "architec_launcher.ico"
    assert ico_path.is_file()
    assert gli.main(["--check", "--out", str(ico_path)]) == 0
    assert "ICON CHECK OK" in capsys.readouterr().out

    # Re-compress the exact same RGBA scanlines at zlib level=1 -> different bytes, identical pixels -> must PASS
    sizes = (16, 32, 48, 256)
    ico_bytes, pngs = gli.build_ico(sizes)
    recomp = {s: _encode_png_from_raw(s, gli._parse_png_rgba_scanlines(pngs[s], s), level=1) for s in sizes}
    alt_ico = _repack_ico_with_pngs(recomp, sizes)
    assert alt_ico != ico_bytes
    alt_path = tmp_path / "alt_zlib.ico"
    alt_path.write_bytes(alt_ico)
    assert gli.main(["--check", "--out", str(alt_path)]) == 0
    out = capsys.readouterr().out
    assert "ICON CHECK OK" in out and "pixels-exact" in out


def test_launcher_icon_check_detects_pixel_tampering(tmp_path, capsys):
    import generate_launcher_icon as gli  # noqa: E402
    sizes = (16, 32, 48, 256)
    _, pngs = gli.build_ico(sizes)
    tampered = dict(pngs)
    raw16 = bytearray(gli._parse_png_rgba_scanlines(pngs[16], 16))
    raw16[1] ^= 0x01  # flip 1 bit in pixel (0, 0) red channel
    tampered[16] = _encode_png_from_raw(16, bytes(raw16), level=9)
    bad_path = tmp_path / "tampered_pixel.ico"
    bad_path.write_bytes(_repack_ico_with_pngs(tampered, sizes))
    assert gli.main(["--check", "--out", str(bad_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "16x16" in out

    # Also detect corrupted CRC in PNG payload
    crc_bad = bytearray(_repack_ico_with_pngs(pngs, sizes))
    crc_bad[-1] ^= 0xFF
    crc_path = tmp_path / "tampered_crc.ico"
    crc_path.write_bytes(bytes(crc_bad))
    assert gli.main(["--check", "--out", str(crc_path)]) == 1
    assert "FAIL" in capsys.readouterr().out


# ---------------------------------------------------------------- Wave 6.6: 5-profile Control Vector preset & --cvec-from
def _synth_cvec_bytes(arch, tensors):
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), 1 if arch else 0)
    if arch:
        out += _s("general.architecture") + struct.pack("<I", 8) + _s(arch)
    off = 0
    for name, dims in tensors:
        out += _s(name) + struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", 0, off)
        off += 32
    return bytes(out)


def test_wave66_cvec_preset_onboarding_and_import(tmp_path, monkeypatch, capsys):
    assert pm.normalize_model_id("archi-s") == "qwen4-35b-a3b-iq4-xs"

    exp_meta = {
        "ud-iq4-xs": ("qwen38-2560d", 2560, [4, 44]),
        "iq3-s": ("qwen38-2560d", 2560, [4, 44]),
        "gyro-m": ("qwen38-2560d", 2560, [4, 44]),
        "qwen4-35b-a3b": ("qwen4-2048d", 2048, [4, 36]),
        "qwen4-35b-a3b-iq4-xs": ("qwen4-2048d", 2048, [4, 36]),
        "m5-nano": ("m5-3072d", 3072, [4, 35]),
    }
    assert set(pm.MODEL_CATALOG) == set(exp_meta)
    for mid, (fam, dim, layers) in exp_meta.items():
        sp = pm.MODEL_CATALOG[mid]
        assert (sp["cvec_family"], sp["cvec_dim"], sp["cvec_layers"]) == (fam, dim, layers)
        cfg = pm.make_config(str(tmp_path), True, mid, loop_adapter=(mid == "qwen4-35b-a3b"))
        cv_blk = cfg["control_vector"]
        assert cv_blk == {
            "enabled": False,
            "preset": "auto",
            "use_preset": True,
            "path": "",
            "mode": "project",
            "dir": "per-layer",
            "layers": layers,
            "default_scale": 1.0,
        }
        assert str(tmp_path) not in json.dumps(cfg)

    src_dir = tmp_path / "ext_src"
    src_dir.mkdir()
    f2560 = src_dir / "a_cvec_2560.gguf"
    f2048 = src_dir / "z_cvec_2048.gguf"
    fbad = src_dir / "bad_2d.gguf"
    f2560.write_bytes(_synth_cvec_bytes("controlvector", [("direction.4", [2560]), ("direction.44", [2560])]))
    f2048.write_bytes(_synth_cvec_bytes("controlvector", [("direction.4", [2048]), ("direction.36", [2048])]))
    fbad.write_bytes(_synth_cvec_bytes("controlvector", [("direction.4", [2, 1024])]))

    app_root = tmp_path / "app"
    # Wrong dimension (2560d imported for 2048d archi-s) -> rc=2 and 0 .gguf left in models/control_vectors
    assert pm.main(["--root", str(app_root), "--model", "archi-s", "--cvec-from", str(f2560), "--write-config-only"]) == 2
    assert not list((app_root / "models" / "control_vectors").glob("*.gguf*"))
    capsys.readouterr()

    # Non-1D tensor & non-https URL rejected cleanly
    assert pm.main(["--root", str(app_root), "--model", "archi-s", "--cvec-from", str(fbad), "--write-config-only"]) == 2
    assert pm.main(["--root", str(app_root), "--model", "archi-s", "--cvec-from", "http://example.invalid/c.gguf", "--write-config-only"]) == 2
    capsys.readouterr()

    # Valid local 2560d import for gyro-m + valid https:// 2048d import for archi-s coexist side-by-side
    assert pm.main(["--root", str(app_root), "--model", "gyro-m", "--cvec-from", str(f2560), "--write-config-only"]) == 0
    blob2048 = f2048.read_bytes()

    class _HttpsResp:
        def __init__(self, data):
            self._buf = data
            self._pos = 0

        def read(self, n):
            b = self._buf[self._pos : self._pos + n]
            self._pos += len(b)
            return b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(pm.urllib.request, "urlopen", lambda req, timeout=0: _HttpsResp(blob2048))
    assert pm.main([
        "--root", str(app_root), "--model", "archi-s",
        "--cvec-from", "https://example.invalid/z_cvec_2048.gguf",
        "--write-config-only",
    ]) == 0
    capsys.readouterr()

    f3072 = src_dir / "m_cvec_3072.gguf"
    f3072.write_bytes(_synth_cvec_bytes("controlvector", [("direction.4", [3072]), ("direction.35", [3072])]))
    assert pm.main(["--root", str(app_root), "--model", "m5-nano", "--cvec-from", str(f3072), "--write-config-only"]) == 0
    capsys.readouterr()

    for mid, (_, _, _) in exp_meta.items():
        matched = pm.find_matching_cvec(str(app_root), mid)
        if mid in ("ud-iq4-xs", "iq3-s", "gyro-m"):
            exp_name = "a_cvec_2560.gguf"
        elif mid == "m5-nano":
            exp_name = "m_cvec_3072.gguf"
        else:
            exp_name = "z_cvec_2048.gguf"
        assert os.path.basename(matched) == exp_name

    assert pm.main(["--root", str(app_root), "--model", "archi-s", "--check-only"]) == 1
    chk_out = capsys.readouterr().out
    assert "cvec_preset  OK (z_cvec_2048.gguf, 2048d L4..36)" in chk_out


def test_calibrated_expert_profile_from_routing(tmp_path, capsys):
    """`build_pack.py profile --from-routing` builds a valid layer-asymmetric STRP v1 profile."""
    n_layers, n_expert = 3, 6
    # Layer 0 is sharp (concentrated on experts 4, 2); Layer 1 is broad (experts 5, 3, 1, 0 all heavily routed);
    # Layer 2 has moderate routing on experts 2, 1.
    def _rec(layer, ids, weights):
        k = len(ids)
        return struct.pack("<2i", layer, k) + struct.pack("<%di" % k, *ids) + struct.pack("<%df" % k, *weights)

    tr1 = tmp_path / "trace1.bin"
    tr2 = tmp_path / "trace2.bin"
    b1 = bytearray()
    for _ in range(10):
        b1 += _rec(0, [4, 2], [0.8, 0.2])
        b1 += _rec(1, [5, 3], [0.6, 0.4])
        b1 += _rec(1, [1, 0], [0.55, 0.45])
        b1 += _rec(2, [2, 1], [0.7, 0.3])
    tr1.write_bytes(bytes(b1))
    tr2.write_bytes(_rec(1, [4, 2], [0.5, 0.5]) * 4)

    out_p = tmp_path / "calib_strp.bin"
    rc = bp.main([
        "profile", str(out_p),
        "--layers", str(n_layers),
        "--experts", str(n_expert),
        "--from-routing", str(tr1), str(tr2),
        "--min-per-layer", "2",
    ])
    assert rc == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["ranked"] == n_layers * n_expert == 18
    assert meta["min_per_layer"] == 2
    assert meta["observed_experts"] == 10

    raw = out_p.read_bytes()
    assert raw[:4] == b"STRP"
    assert struct.unpack_from("<5I", raw, 4) == (1, n_layers, n_expert, 18, 18)
    pairs = [struct.unpack_from("<2H", raw, 24 + 4 * i) for i in range(18)]
    ranks = struct.unpack_from("<18i", raw, 24 + 18 * 4)
    assert len(set(pairs)) == 18
    for r_idx, (l, e) in enumerate(pairs):
        assert ranks[l * n_expert + e] == r_idx

    # First 3*2 = 6 slots satisfy the per-layer floor (each layer gets its own top-2 hottest experts round-robin;
    # in Layer 1, counts tie at 10 for {5,1,0,3} and weight_sum orders them 5(6.0) > 1(5.5) > 0(4.5) > 3(4.0)).
    assert pairs[:6] == [(0, 4), (1, 5), (2, 2), (0, 2), (1, 1), (2, 1)]
    # Next 4 slots allocate asymmetrically to broad Layer 1's remaining observed experts (0, 3, 2, 4) before unobserved tail!
    assert pairs[6:10] == [(1, 0), (1, 3), (1, 2), (1, 4)]
    # Thus at a 10-slot budget, Layer 1 receives 6 slots while sharp Layers 0 and 2 receive 2 slots each.
    top10_per_layer = [sum(1 for l, _ in pairs[:10] if l == lid) for lid in range(n_layers)]
    assert top10_per_layer == [2, 6, 2]

    # Empty or corrupted trace is rejected cleanly instead of silently writing an uncalibrated file.
    empty_tr = tmp_path / "empty.bin"
    empty_tr.write_bytes(b"")
    with pytest.raises(ValueError, match="no routing lookups"):
        bp.write_calibrated_expert_profile(str(tmp_path / "bad.bin"), [str(empty_tr)], n_layers=3, n_expert=6)
    bad_tr = tmp_path / "bad.bin"
    bad_tr.write_bytes(struct.pack("<2i", 99, 2) + b"\x00" * 16)
    with pytest.raises(ValueError, match="invalid routing record"):
        bp.write_calibrated_expert_profile(str(tmp_path / "bad2.bin"), [str(bad_tr)], n_layers=3, n_expert=6)


def test_prepare_model_uma_64k_preset_and_ephemeral_mode(tmp_path):
    """`arc-140v-uma-32gb-64k` 64K UMA preset and `--ephemeral` confidential zero-disk config generation."""
    assert pm.normalize_gpu_preset("arc-140v-uma-32gb-64k") == "arc-140v-uma-32gb-64k"
    assert pm.normalize_gpu_preset("258v-64k") == "arc-140v-uma-32gb-64k"
    assert pm.normalize_gpu_preset("uma-64k") == "arc-140v-uma-32gb-64k"

    cfg_64k = pm.make_config(str(tmp_path), vision=True, model=None, gpu_preset="arc-140v-uma-32gb-64k")
    args_64k = cfg_64k["args"]
    assert args_64k[args_64k.index("--max-context") + 1] == "65536"
    assert args_64k[args_64k.index("--kv") + 1] == "int8"
    assert args_64k[args_64k.index("--pcie-frac") + 1] == "1.00"
    assert args_64k[args_64k.index("--spec") + 1] == "4"
    assert args_64k[args_64k.index("--ple-io") + 1] == "direct"
    assert args_64k[args_64k.index("--mtp") + 1] == "auto"
    assert "--ephemeral" not in args_64k

    rc = pm.main([
        "--root", str(tmp_path),
        "--gpu-preset", "arc-140v-uma-32gb",
        "--max-context", "65536",
        "--ephemeral",
        "--write-config-only",
    ])
    assert rc == 0
    written = json.loads((tmp_path / "config" / "architec.json").read_text(encoding="utf-8"))
    assert written["ephemeral"] is True
    assert written["log"] is None
    assert written["conversation_save"] == ""
    assert written["expert_profile_save"] == ""
    assert written["vision"]["cache_max"] == 0
    w_args = written["args"]
    assert w_args[w_args.index("--max-context") + 1] == "65536"
    assert "--ephemeral" in w_args

def test_make_config_qwen4_lang_guard_and_top_nsigma_defaults(tmp_path):
    r = str(tmp_path)
    for m in (Q4, "qwen4-35b-a3b-iq4-xs"):
        cfg = pm.make_config(r, True, m)
        assert cfg["lang_guard"] == {"enabled": True, "mode": "auto", "relax_consecutive_hits": 0}, m
        assert cfg["top_nsigma"] == 1.2, m
    for m in ("ud-iq4-xs", "iq3-s", "gyro-m"):
        cfg = pm.make_config(r, True, m)
        assert "lang_guard" not in cfg and "top_nsigma" not in cfg, m
