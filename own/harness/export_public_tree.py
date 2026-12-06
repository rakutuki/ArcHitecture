#!/usr/bin/env python3
# Origin: own (ArcHitecture)
"""own/harness/export_public_tree.py - 公開用スナップショットの書き出し（標準ライブラリのみ）。

--source のエンジンリポジトリから、git ls-files の一覧だけを --dest へ複製する（.git / build-nb-b2 / cold /
__pycache__ は複製しない）。除外一覧（ゲート 7）に当たるファイルも複製しない。--source は変更しない。
書き出した木に release_audit のゲート 1,2,3,4,7 を実行し、全部通ったときだけ 0 を返す。
SHA256 一覧は木の外（--manifest-out、既定は <dest>.SHA256SUMS.txt）へ書く。
git push は行わない。--init-orphan-git はローカルだけの単一コミットを作る（remote は設定しない）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_audit as ra  # noqa: E402

AUDIT_GATES = {1, 2, 3, 4, 7}


def _excluded(rel: str) -> bool:
    return bool(ra.gate7_hits(rel)) or ra._skipped(rel)


def export_tree(source: Path, dest: Path, include_untracked: bool = False) -> tuple[list[str], list[str]]:
    source = source.resolve()
    args = ["ls-files", "-z", "--cached"]
    if include_untracked:
        args += ["--others", "--exclude-standard"]
    raw = ra._git(source, *args)
    copied, skipped = [], []
    for b in sorted({x for x in raw.split(b"\0") if x}):
        rel = b.decode("utf-8", "replace")
        src = source / rel
        if not src.is_file() or src.is_symlink():
            continue
        if _excluded(rel):
            skipped.append(rel)
            continue
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        copied.append(rel)
    return copied, skipped


def write_manifest(dest: Path, files: list[str], manifest: Path) -> None:
    lines = []
    for rel in sorted(files):
        h = hashlib.sha256((dest / rel).read_bytes()).hexdigest()
        lines.append(f"{h}  {rel}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def init_orphan(dest: Path) -> None:
    def g(*a: str) -> None:
        subprocess.run(["git", "-C", str(dest), *a], check=True, capture_output=True)
    g("init", "-b", "main")
    g("add", "-A")
    g("-c", "user.name=hermes-agent", "-c", "user.email=hermes-agent@users.noreply.github.com",
      "commit", "-m", "ArcHitecture public release snapshot")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="公開用スナップショットの書き出しと検査")
    ap.add_argument("--source", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--manifest-out")
    ap.add_argument("--internal-sources-dir")
    ap.add_argument("--base-ref", help="上流の行を除外判定する基準（source の git で解決）。ゲート 3 の誤検出を減らす")
    ap.add_argument("--audit-json-out")
    ap.add_argument("--include-untracked", action="store_true", help="未追跡（無視外）のファイルも対象にする（未コミットの作業中のみ）")
    ap.add_argument("--init-orphan-git", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    source, dest = Path(a.source).resolve(), Path(a.dest).resolve()
    if not ra.is_git(source):
        print("source is not a git repository")
        return 2
    if dest.exists() and any(dest.iterdir()):
        print("dest exists and is not empty")
        return 2
    if dest == source or source in dest.parents:
        print("dest must be outside source")
        return 2
    dest.mkdir(parents=True, exist_ok=True)
    copied, skipped = export_tree(source, dest, a.include_untracked)
    manifest = Path(a.manifest_out) if a.manifest_out else dest.parent / (dest.name + ".SHA256SUMS.txt")
    write_manifest(dest, copied, manifest)
    print(f"exported={len(copied)} skipped_by_exclusion={len(skipped)}")
    rep = ra.run_audit(dest, internal_sources_dir=Path(a.internal_sources_dir) if a.internal_sources_dir else None,
                       gates=AUDIT_GATES, base_ref=a.base_ref, base_root=source if a.base_ref else None)
    rep["export"] = {"files": len(copied), "skipped_by_exclusion": len(skipped), "include_untracked": a.include_untracked}
    for k, v in rep["gates"].items():
        print(f"{k}: {v['status']} (findings={v['count']})")
    print("AUDIT:", rep["overall"])
    if a.audit_json_out:
        o = Path(a.audit_json_out)
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(rep, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    if rep["overall"] != "pass":
        return 1
    if a.init_orphan_git:
        init_orphan(dest)
        print("orphan git initialized (local only, no remote)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
