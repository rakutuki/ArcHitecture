#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Reproducible release packager / verifier for ArcHitecture-core.

Creates (deterministically):
  ArcHitecture-core-<ver>-src.zip                  source archive (git archive, or filtered tree walk)
  ArcHitecture-core-<ver>-<target-arch>.zip         Windows binary bundle (needs --build-dir); <target-arch> from --target-arch,
                                                   default win-x64-b70-b65-x86_64_v3 (ArcHitecture-H generic build),
                                                   e.g. win-x64-b70-zen5 for the zen5-b70-native build
  SHA256SUMS.txt, release-manifest.json            top-level checksums / manifest

`--verify` re-hashes everything in --out-dir and re-asserts "zero external DLL".
Pure Python standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import audit_zero_deps as azd  # noqa: E402

FIXED_DATE = (2026, 12, 10, 0, 0, 0)
REQUIRED_BINARIES = (
    "architec.exe", "architec-q4.exe", "architec-ds4.exe", "architec-m5.exe", "architec-mg.exe",
    "architec-vision.exe", "architec-ds4-vision.exe", "architec-launcher.exe", "architec-device.exe",
    "architec-gguf.exe", "architec-dequant.exe", "architec-plan.exe", "architec-ds4-quant.exe",
)
PE_CHECKED = (
    "architec.exe", "architec-q4.exe", "architec-ds4.exe", "architec-m5.exe", "architec-mg.exe",
    "architec-vision.exe", "architec-ds4-vision.exe", "architec-launcher.exe", "architec-device.exe",
    "architec-ds4-quant.exe",
)
BUNDLE_FILES = (
    "own/weights/b70_pack_converter.py", "own/weights/__init__.py",
    "tools/build_pack.py", "tools/prepare_model.py", "tools/make_draft_vocab.py", "tools/audit_zero_deps.py", "tools/package_release.py",
    "tools/calibrate_cvec.py", "tools/import_m5_cvec_recipe.py", "tools/diagnose_pc.py", "tools/profile_m5_experts.py",
    "tools/calibrate_mg_cvec.py", "tools/import_mg_cvec_recipe.py", "tools/inspect_mg_gguf.py",
    "tools/calibrate_ds4_ja_profile.py",
    "tools/calibrate_ds4_dspark_ja_head.py",
    "tools/ds4_quantize_dense_trunk.py",
    "tools/generate_launcher_icon.py",
    "assets/icon_master.svg", "assets/favicon.svg", "assets/m5-expert-profile-factory.json",
    "config/architec.example.json", "config/architec-x.example.json", "config/architec-m5.example.json",
    "config/architec-mg.example.json", "config/architec-258v-s-24gb.example.json", "config/architec-258v-mg-iq3xxs.example.json",
    "setup.bat", "download_model.bat", "start.bat", "requirements.txt",
    "COPYING", "COPYING.LESSER", "LICENSE", "own/LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md",
    "README.md", "README.ja.md", "CHANGELOG.md",
    "docs/GUI.md", "docs/GUI.ja.md",
    "docs/CLI.md", "docs/CLI.ja.md",
    "docs/BUILD.md", "docs/BUILD.ja.md",
    "docs/BENCHMARKS.md", "docs/BENCHMARKS.ja.md",
    "docs/ARCHITECTURE.md", "docs/ARCHITECTURE.ja.md",
    "docs/AI_AGENT_OPTIMIZATION_MANUAL_EN.md", "docs/AI_AGENT_OPTIMIZATION_MANUAL_JA.md",
)
SRC_EXCLUDE_DIRS = set(azd.SKIP_DIRS) | {"dist", ".venv", "venv", "data", "models"}
REQUIRED_BUNDLE_LICENSE_FILES = ("COPYING", "COPYING.LESSER", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
RELEASE_LICENSE = "LGPL-3.0-or-later AND MIT"
INNER_SUMS = "SHA256SUMS.txt"
MANIFEST = "release-manifest.json"
DEFAULT_TARGET_ARCH = "win-x64-b70-b65-x86_64_v3"   # ArcHitecture-H: generic x86-64-v3 CPU + Arc Pro B70/B65


class ReleaseError(Exception):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo: pathlib.Path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except OSError:
        pass
    return "unknown"


def _zinfo(name: str, mode: int) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(name, FIXED_DATE)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 3
    zi.external_attr = (0o100000 | mode) << 16
    return zi


def write_zip(dest: pathlib.Path, entries: dict[str, bytes], exec_prefixes: tuple[str, ...] = ()) -> None:
    """Write entries (name -> bytes) in sorted order with fixed metadata."""
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w") as zf:
        for name in sorted(entries):
            mode = 0o755 if name.startswith(exec_prefixes) and exec_prefixes else 0o644
            zf.writestr(_zinfo(name, mode), entries[name], zipfile.ZIP_DEFLATED, 9)
    os.replace(tmp, dest)


def build_source_archive(repo: pathlib.Path, version: str, out_dir: pathlib.Path) -> pathlib.Path:
    dest = out_dir / f"ArcHitecture-core-{version}-src.zip"
    prefix = f"ArcHitecture-core-{version}/"
    if (repo / ".git").exists():
        try:
            r = subprocess.run(
                ["git", "-C", str(repo), "archive", "--format=zip", f"--prefix={prefix}", "-o", str(dest), "HEAD"],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and dest.is_file():
                return dest
            print(f"[warn] git archive failed ({r.stderr.strip()[:120]}); falling back to tree walk", file=sys.stderr)
        except OSError:
            print("[warn] git unavailable; falling back to tree walk", file=sys.stderr)
    entries: dict[str, bytes] = {}
    for root, dirs, fns in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SRC_EXCLUDE_DIRS and not d.startswith("build")]
        for fn in fns:
            p = pathlib.Path(root) / fn
            rel = p.relative_to(repo).as_posix()
            entries[prefix + rel] = p.read_bytes()
    write_zip(dest, entries)
    return dest


def collect_bundle(repo: pathlib.Path, build_dir: pathlib.Path) -> tuple[dict[str, bytes], dict]:
    # --- hard assertion: zero external DLLs next to the binaries ---
    dlls = sorted(p.name for p in build_dir.iterdir() if p.is_file() and p.suffix.lower() == ".dll")
    if dlls:
        raise ReleaseError(f"dll_count != 0 in build dir: {dlls}")

    entries: dict[str, bytes] = {}
    bins: dict[str, dict] = {}
    pe_imports: dict[str, list[str]] = {}
    for b in REQUIRED_BINARIES:
        p = build_dir / b
        if not p.is_file():
            raise ReleaseError(f"required binary missing: {b}")
        data = p.read_bytes()
        entries[f"bin/{b}"] = data
        bins[b] = {"sha256": sha256_bytes(data), "size": len(data)}

    for b in PE_CHECKED:
        try:
            imps = azd.parse_pe_imports(build_dir / b)
        except ValueError as e:
            raise ReleaseError(f"PE parse failed for {b}: {e}") from e
        pe_imports[b] = imps
        vision = "vision" in b.lower()
        launcher = "launcher" in b.lower()
        ds4_quant = "ds4-quant" in b.lower()  # pure-CPU MIT quantizer: no GPU runtime DLLs allowed
        for dll in imps:
            low = dll.lower()
            if any(bad in low for bad in azd.FORBIDDEN_PE_DLL_SUBSTR):
                raise ReleaseError(f"{b} imports forbidden external DLL: {dll}")
            if (vision or launcher or ds4_quant) and any(bad in low for bad in azd.FORBIDDEN_VISION_GPU_SUBSTR):
                raise ReleaseError(f"{b} imports forbidden GPU DLL: {dll}")

    bj = build_dir / "BUILD.json"
    if not bj.is_file():
        raise ReleaseError("BUILD.json missing in build dir")
    entries["BUILD.json"] = bj.read_bytes()

    serve = repo / "own/serve"
    if not serve.is_dir():
        raise ReleaseError("own/serve/ missing")
    n_serve = 0
    for p in sorted(serve.rglob("*.py")):
        rel = p.relative_to(repo).as_posix()
        if "__pycache__" in rel.split("/"):
            continue
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            continue
        entries[rel] = p.read_bytes()
        n_serve += 1
    if n_serve == 0:
        raise ReleaseError("no own/serve/*.py found")

    mg_dir = repo / "own/mg"
    if not mg_dir.is_dir():
        raise ReleaseError("own/mg/ missing")
    n_mg = 0
    for p in sorted(mg_dir.rglob("*.py")):
        rel = p.relative_to(repo).as_posix()
        if "__pycache__" in rel.split("/"):
            continue
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            continue
        entries[rel] = p.read_bytes()
        n_mg += 1
    if n_mg == 0:
        raise ReleaseError("no own/mg/*.py found")

    for rel in BUNDLE_FILES:
        p = repo / rel
        if not p.is_file():
            raise ReleaseError(f"bundle file missing: {rel}")
        entries[rel] = p.read_bytes()

    if any(n.lower().endswith(".dll") for n in entries):
        raise ReleaseError("dll found among bundle entries")
    if any(n.lower().endswith((".gguf", ".gguf_file")) for n in entries):
        raise ReleaseError("gguf weight file found among bundle entries")
    if any(n.lower().endswith(".safetensors") for n in entries):
        raise ReleaseError("safetensors weight file found among bundle entries")

    sums = "".join(f"{sha256_bytes(entries[n])}  {n}\n" for n in sorted(entries))
    entries[INNER_SUMS] = sums.encode("utf-8")
    return entries, {"binaries": bins, "pe_imports": pe_imports, "files": len(entries)}


def write_top_sums(out_dir: pathlib.Path, names: list[str]) -> None:
    lines = "".join(f"{sha256_file(out_dir / n)}  {n}\n" for n in sorted(names))
    (out_dir / "SHA256SUMS.txt").write_text(lines, encoding="utf-8", newline="\n")


def parse_sums(text: str) -> list[tuple[str, str]]:
    out = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        m = re.fullmatch(r"([0-9a-fA-F]{64})\s[ *]?(.+)", ln.strip())
        if not m:
            raise ReleaseError(f"malformed checksum line: {ln[:60]!r}")
        out.append((m.group(1).lower(), m.group(2)))
    return out


def verify(out_dir: pathlib.Path) -> list[str]:
    errors: list[str] = []
    sums_p = out_dir / "SHA256SUMS.txt"
    if not sums_p.is_file():
        return [f"SHA256SUMS.txt not found in {out_dir.name}"]
    entries = parse_sums(sums_p.read_text(encoding="utf-8"))
    listed = set()
    root = out_dir.resolve()
    for digest, name in entries:
        listed.add(name)
        p = (out_dir / name).resolve()
        if root not in p.parents:
            errors.append(f"unsafe path in SHA256SUMS: {name}")
            continue
        if not p.is_file():
            errors.append(f"missing: {name}")
        elif sha256_file(p) != digest:
            errors.append(f"hash mismatch: {name}")
    for z in sorted(out_dir.glob("*.zip")):
        if z.name not in listed:
            errors.append(f"zip not listed in SHA256SUMS: {z.name}")
            continue
        if not z.is_file():
            continue
        try:
            zf = zipfile.ZipFile(z)
        except zipfile.BadZipFile:
            errors.append(f"bad zip: {z.name}")
            continue
        with zf:
            bad = zf.testzip()
            if bad:
                errors.append(f"corrupt member {bad} in {z.name}")
            names = [i.filename for i in zf.infolist()]
            for n in names:
                low = n.lower()
                if low.endswith((".gguf", ".gguf_file")):
                    errors.append(f"gguf file in archive {z.name}: {n}")
                if low.endswith(".safetensors"):
                    errors.append(f"safetensors file in archive {z.name}: {n}")
            if "-win-x64-" not in z.name:
                continue
            for n in names:
                if n.lower().endswith(".dll"):
                    errors.append(f"dll in bundle {z.name}: {n}")
            for req in REQUIRED_BUNDLE_LICENSE_FILES:
                if req not in names:
                    errors.append(f"{z.name}: required license file missing: {req}")
            if INNER_SUMS not in names:
                errors.append(f"{z.name}: inner {INNER_SUMS} missing")
                continue
            inner = parse_sums(zf.read(INNER_SUMS).decode("utf-8"))
            inner_names = set()
            for digest, n in inner:
                inner_names.add(n)
                if n not in names:
                    errors.append(f"{z.name}: inner entry missing: {n}")
                elif sha256_bytes(zf.read(n)) != digest:
                    errors.append(f"{z.name}: inner hash mismatch: {n}")
            for n in names:
                if n != INNER_SUMS and not n.endswith("/") and n not in inner_names:
                    errors.append(f"{z.name}: unlisted member: {n}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="ArcHitecture-core reproducible release packager")
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--version", default="v1.0.0")
    ap.add_argument("--target-arch", default=DEFAULT_TARGET_ARCH,
                    help="bundle name suffix, must start with 'win-x64-' (default %(default)s; e.g. win-x64-b70-zen5)")
    ap.add_argument("--src-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    try:
        if args.verify:
            errs = verify(out_dir)
            if errs:
                for e in errs:
                    print(f"FAIL: {e}")
                return 1
            print(f"VERIFY OK: {out_dir.name} (checksums match, dll_count=0, gguf_count=0, safetensors_count=0)")
            return 0

        if not re.fullmatch(r"[A-Za-z0-9._-]+", args.version):
            raise ReleaseError(f"invalid version string: {args.version!r}")
        if not re.fullmatch(r"win-x64-[A-Za-z0-9._-]+", args.target_arch):
            raise ReleaseError(f"invalid --target-arch (must be win-x64-<name>): {args.target_arch!r}")
        repo = pathlib.Path(args.repo).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        archives: list[pathlib.Path] = [build_source_archive(repo, args.version, out_dir)]
        extra: dict = {}
        if args.build_dir and not args.src_only:
            build_dir = pathlib.Path(args.build_dir).resolve()
            if not build_dir.is_dir():
                raise ReleaseError(f"build dir not found: {build_dir.name}")
            entries, extra = collect_bundle(repo, build_dir)
            bundle = out_dir / f"ArcHitecture-core-{args.version}-{args.target_arch}.zip"
            write_zip(bundle, entries, exec_prefixes=("bin/",))
            archives.append(bundle)
        elif not args.src_only:
            print("[info] --build-dir not given: source archive only")

        manifest = {
            "version": args.version,
            "license": RELEASE_LICENSE,
            "commit": git_commit(repo),
            "archives": [{"name": a.name, "size": a.stat().st_size, "sha256": sha256_file(a)} for a in archives],
            "binaries": extra.get("binaries", {}),
            "pe_imports": extra.get("pe_imports", {}),
            "dll_count": 0,
            "gguf_count": 0,
            "safetensors_count": 0,
        }
        (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        write_top_sums(out_dir, [a.name for a in archives] + [MANIFEST])
        for a in archives:
            print(f"  {a.name}  {a.stat().st_size} bytes  sha256={sha256_file(a)}")
        errs = verify(out_dir)
        if errs:
            for e in errs:
                print(f"FAIL: {e}")
            return 1
        print("PACKAGE OK (self-verify passed, dll_count=0, gguf_count=0, safetensors_count=0)")
        return 0
    except ReleaseError as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
