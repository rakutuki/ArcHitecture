#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Static AVX-512 instruction audit for the generic x86-64-v3 build (ArcHitecture-H).

Scans the object files of a build directory (or the .obj / .exe files named on the command line), disassembles them with
llvm-objdump or Visual Studio `dumpbin /DISASM` (auto-detected, or --disassembler), and proves two things:

  1. every generic .obj (anything that is not on the allow-list) contains 0 AVX-512 constructs:
       zmm0..zmm31, xmm16..31 / ymm16..31, mask registers k0..k7, {k1}..{k7}, {z}, {1toN}, {sae}/{rn-sae}, AVX-512-only
       mnemonics, and EVEX-encoded instructions (first opcode byte 0x62 - always EVEX in 64-bit mode, which also catches
       the 128/256-bit EVEX forms such as an EVEX vpdpbusd);
  2. the allow-listed AVX-512 objects really contain AVX-512 instructions (the disassembler is not silently empty).

Allow-list (the only translation units compiled with AVX-512 flags in the generic build):
  expert.cpp.obj, iq_avx512.cpp.obj, tq_avx512.cpp.obj, pinned_copy_avx512.cpp.obj, vision_kernels_avx512.cpp.obj

Exit code: 0 = PASS, 1 = FAIL (also when no disassembler is found or nothing could be parsed: fail closed).
An explicitly named .exe is reported as an image: it legitimately contains the allow-listed code, so its count is
informational and does not fail the audit.  Pure Python standard library only.

  python tools/audit_avx512_isa.py --build-dir build [--json-out report.json] [--disassembler PATH] [--jobs N]
  python tools/audit_avx512_isa.py build/CMakeFiles/archi_vision_kernels.dir/engine/vision/vision_dispatch.cpp.obj
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Iterable, Iterator

ALLOWED_AVX512_OBJS = (
    "expert.cpp.obj",
    "iq_avx512.cpp.obj",
    "tq_avx512.cpp.obj",
    "pinned_copy_avx512.cpp.obj",
    "vision_kernels_avx512.cpp.obj",
    "ds4_iq1s_avx512.cpp.obj",
    "m5_mxfp4_avx512.cpp.obj",
)

SKIP_PATH_PARTS = ("CMakeScratch", "CompilerId", "CMakeTmp")

# ---- classification of one disassembled instruction ---------------------------------------------------------------
_RE_ZMM = re.compile(r"zmm\d+", re.I)
_RE_HIGH = re.compile(r"[xy]mm(?:1[6-9]|2\d|3[01])", re.I)
_RE_KREG = re.compile(r"k[0-7]", re.I)
# operands are split into tokens and a register must be a whole token: a mangled symbol such as "??_C@_1EG@...?k0n0..."
# (a string literal reference) must never look like the mask register k0
_RE_TOKEN_SPLIT = re.compile(r"[\s,\[\]\(\)\{\}\+\*\-:]+")
_RE_MASKSYN = re.compile(r"\{\s*z\s*\}|\{\s*1to\d+\s*\}|\{\s*(?:rn-|rd-|ru-|rz-)?sae\s*\}", re.I)
_RE_MNEMONIC = re.compile(
    r"^(?:k(?:mov|and|andn|or|xor|xnor|not|shift[lr]|unpck|test|ortest|add)[bwdq]"
    r"|vpermi2[bwdq]|vpermt2[bwdq]|vpermb|vpermw|vpternlog[dq]|vpcompress[bwdq]|vpexpand[bwdq]|vcompress(?:ps|pd)"
    r"|vexpand(?:ps|pd)|vpopcnt[bwdq]|vpmov(?:m2[bwdq]|[bwdq]2m)|vpmov(?:us|s)?(?:db|dw|qb|qd|qw|wb)"
    r"|vgetexp(?:ps|pd|ss|sd)|vgetmant(?:ps|pd|ss|sd)|vscalef(?:ps|pd|ss|sd)|vrcp14(?:ps|pd|ss|sd)"
    r"|vrsqrt14(?:ps|pd|ss|sd)|vrndscale(?:ps|pd|ss|sd)|vfpclass(?:ps|pd|ss|sd)|vrangep[sd]|vreducep[sd]"
    r"|vpscatter[dq][dq]|vscatter[dq]p[sd]|valign[dq]|vpro[lr]v?[dq]|vpsrav[wq]|vpsraq|vpmullq|vpmadd52[hl]uq"
    r"|vmovdqu(?:8|16|32|64)|vmovdqa(?:32|64)|vbroadcast[fi](?:32x[248]|64x[24])|vextract[fi](?:32x[48]|64x[24])"
    r"|vinsert[fi](?:32x[48]|64x[24])|vshuf[fi](?:32x4|64x2)|vpbroadcastmb2q|vpconflict[dq]|vplzcnt[dq]"
    r"|vcvtt?u(?:dq|qq)2(?:ps|pd)|vcvtqq2(?:ps|pd)|vcvtt?(?:ps|pd)2u?qq|vcvtt?(?:ps|pd)2udq)$",
    re.I,
)

_CATS = ("zmm", "high_regs", "mask_regs", "mask_syntax", "mnemonics", "evex_bytes")


def classify(first_byte: str | None, mnemonic: str, operands: str) -> list[str]:
    """AVX-512 categories hit by one instruction (empty list: none)."""
    hit: list[str] = []
    text = operands
    tokens = [t.lstrip("%") for t in _RE_TOKEN_SPLIT.split(operands) if t]
    if any(_RE_ZMM.fullmatch(t) for t in tokens):
        hit.append("zmm")
    if any(_RE_HIGH.fullmatch(t) for t in tokens):
        hit.append("high_regs")
    if any(_RE_KREG.fullmatch(t) for t in tokens):
        hit.append("mask_regs")
    if _RE_MASKSYN.search(text):
        hit.append("mask_syntax")
    if _RE_MNEMONIC.match(mnemonic):
        hit.append("mnemonics")
    if first_byte is not None and first_byte.upper() == "62":
        hit.append("evex_bytes")
    return hit


# ---- disassembler output parsers ---------------------------------------------------------------------------------
# dumpbin /DISASM:   "  0000000000000020: 62 B1 7C 48 10 04  vmovups     zmm0,zmmword ptr [rdx+r9]"
_RE_DUMPBIN_FULL = re.compile(r"^\s+[0-9A-Fa-f]{8,16}:\s([0-9A-Fa-f]{2}(?: [0-9A-Fa-f]{2})*)\s{2,}(\S.*?)\s*$")
# llvm-objdump -d:   "      10: 62 f1 7c 48 10 00           \tvmovups\t(%rax), %zmm0"
_RE_LLVM = re.compile(r"^\s*[0-9a-fA-F]+:\s+((?:[0-9a-fA-F]{2}\s)+)\s*(\S.*?)\s*$")


def _split_insn(text: str) -> tuple[str, str]:
    parts = text.split(None, 1)
    mnem = parts[0] if parts else ""
    # llvm prints prefixes ("{vex}", "lock", "rep") as part of the text: use the last word before the operands
    while mnem.lower() in ("{vex}", "{vex2}", "{vex3}", "{evex}", "lock", "rep", "repe", "repne", "bnd", "notrack") and len(parts) > 1:
        parts = parts[1].split(None, 1)
        mnem = parts[0] if parts else ""
    return mnem, (parts[1] if len(parts) > 1 else "")


def parse_instructions(lines: Iterable[str], fmt: str) -> Iterator[tuple[str, str, str]]:
    """Yield (first_byte, mnemonic, operands) per instruction line of a disassembly."""
    rx = _RE_DUMPBIN_FULL if fmt == "dumpbin" else _RE_LLVM
    for line in lines:
        m = rx.match(line.rstrip("\r\n"))
        if not m:
            continue
        raw, text = m.group(1), m.group(2)
        if not text:
            continue
        first = raw.split()[0]
        mnem, ops = _split_insn(text)
        yield first, mnem, ops


def scan_lines(lines: Iterable[str], fmt: str, sample_limit: int = 5) -> dict:
    res = {"instructions": 0, "hits": {c: 0 for c in _CATS}, "total": 0, "samples": []}
    for first, mnem, ops in parse_instructions(lines, fmt):
        res["instructions"] += 1
        cats = classify(first, mnem, ops)
        if cats:
            res["total"] += 1
            for c in cats:
                res["hits"][c] += 1
            if len(res["samples"]) < sample_limit:
                res["samples"].append(f"{mnem} {ops}".strip()[:120])
    return res


# ---- disassembler discovery --------------------------------------------------------------------------------------
def _glob_first(patterns: list[str]) -> str | None:
    for pat in patterns:
        found = sorted(glob.glob(pat))
        if found:
            return found[-1]
    return None


def find_disassembler(explicit: str = "") -> tuple[str, str] | None:
    """(path, fmt) with fmt in {'llvm', 'dumpbin'}; llvm-objdump is preferred."""
    if explicit:
        name = os.path.basename(explicit).lower()
        return (explicit, "dumpbin" if "dumpbin" in name else "llvm")
    for exe in ("llvm-objdump", "llvm-objdump.exe"):
        p = shutil.which(exe)
        if p:
            return (p, "llvm")
    roots = [os.environ.get("ONEAPI_ROOT", ""), r"C:\Program Files (x86)\Intel\oneAPI", r"C:\Program Files\Intel\oneAPI"]
    for root in [r for r in roots if r]:
        p = _glob_first([os.path.join(root, "compiler", "*", "bin", "compiler", "llvm-objdump.exe"),
                         os.path.join(root, "compiler", "*", "bin", "llvm-objdump.exe")])
        if p:
            return (p, "llvm")
    p = shutil.which("dumpbin") or shutil.which("dumpbin.exe")
    if p:
        return (p, "dumpbin")
    vc = os.environ.get("VCToolsInstallDir", "")
    cands: list[str] = []
    if vc:
        cands.append(os.path.join(vc, "bin", "Hostx64", "x64", "dumpbin.exe"))
    for pf in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
        cands.append(os.path.join(pf, "Microsoft Visual Studio", "*", "*", "VC", "Tools", "MSVC", "*", "bin", "Hostx64", "x64", "dumpbin.exe"))
    p = _glob_first(cands)
    return (p, "dumpbin") if p else None


def disassemble_cmd(tool: str, fmt: str, path: str) -> list[str]:
    if fmt == "dumpbin":
        return [tool, "/NOLOGO", "/DISASM", path]
    return [tool, "-d", "-M", "intel", path]


def scan_file(tool: str, fmt: str, path: pathlib.Path) -> dict:
    cmd = disassemble_cmd(tool, fmt, str(path))
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    except OSError as e:
        return {"error": f"cannot run disassembler: {e}"}
    assert proc.stdout is not None
    res = scan_lines(proc.stdout, fmt)
    rc = proc.wait()
    if rc != 0:
        res["error"] = f"disassembler exit code {rc}"
    return res


# ---- driver ------------------------------------------------------------------------------------------------------
def collect_objects(build_dir: pathlib.Path) -> list[pathlib.Path]:
    out = []
    for p in sorted(build_dir.rglob("*.obj")):
        if any(part in SKIP_PATH_PARTS for part in p.parts):
            continue
        out.append(p)
    return out


def audit(paths: list[pathlib.Path], tool: str, fmt: str, jobs: int, strict_allowlist: bool, root: pathlib.Path | None) -> dict:
    results: list[dict] = []

    def work(p: pathlib.Path) -> dict:
        r = scan_file(tool, fmt, p)
        r["path"] = str(p.relative_to(root)) if root and p.is_relative_to(root) else str(p)
        r["name"] = p.name
        r["kind"] = "image" if p.suffix.lower() in (".exe", ".dll") else "object"
        r["allowed_avx512"] = p.name in ALLOWED_AVX512_OBJS
        return r

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        results = list(ex.map(work, paths))

    findings: list[dict] = []
    total_insn = 0
    for r in results:
        total_insn += r.get("instructions", 0)
        if "error" in r:
            findings.append({"file": r["path"], "kind": "disassembly_error", "detail": r["error"]})
            continue
        if r["kind"] == "image":
            continue
        if r["allowed_avx512"]:
            if r["total"] == 0:
                findings.append({"file": r["path"], "kind": "allowed_obj_without_avx512",
                                 "detail": "no AVX-512 instruction found: the disassembler / parser is not working"})
        elif r["total"] > 0:
            findings.append({"file": r["path"], "kind": "avx512_in_generic_obj", "count": r["total"],
                             "hits": {k: v for k, v in r["hits"].items() if v}, "samples": r["samples"]})
    seen = {r["name"] for r in results if r["kind"] == "object"}
    if strict_allowlist:
        for n in ALLOWED_AVX512_OBJS:
            if n not in seen:
                findings.append({"file": n, "kind": "allowed_obj_missing", "detail": "expected in the build directory"})
    if total_insn == 0:
        findings.append({"file": "(all)", "kind": "nothing_parsed", "detail": "0 instructions parsed from every input"})
    n_obj = sum(1 for r in results if r["kind"] == "object")
    n_allowed = sum(1 for r in results if r["allowed_avx512"])
    return {
        "disassembler": {"tool": os.path.basename(tool), "format": fmt},
        "files_scanned": len(results),
        "objects": n_obj,
        "generic_objects": n_obj - n_allowed,
        "allowed_avx512_objects": n_allowed,
        "instructions_parsed": total_insn,
        "avx512_instructions_in_generic_objects": sum(r.get("total", 0) for r in results if r["kind"] == "object" and not r["allowed_avx512"]),
        "avx512_instructions_in_allowed_objects": sum(r.get("total", 0) for r in results if r["allowed_avx512"]),
        "findings": findings,
        "result": "PASS" if not findings else "FAIL",
        "files": [{k: v for k, v in r.items() if k != "samples"} for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="static AVX-512 audit of the generic x86-64-v3 build")
    ap.add_argument("inputs", nargs="*", help=".obj / .exe files to scan (in addition to --build-dir)")
    ap.add_argument("--build-dir", default="", help="scan every .obj below this directory")
    ap.add_argument("--disassembler", default="", help="llvm-objdump or dumpbin (default: auto-detect)")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2))))
    args = ap.parse_args(argv)

    if not args.build_dir and not args.inputs:
        ap.error("give --build-dir and/or at least one .obj/.exe")
    found = find_disassembler(args.disassembler)
    if not found:
        print("FAIL: no disassembler found (llvm-objdump or Visual Studio dumpbin); use --disassembler")
        return 1
    tool, fmt = found

    paths: list[pathlib.Path] = []
    root: pathlib.Path | None = None
    if args.build_dir:
        root = pathlib.Path(args.build_dir).resolve()
        if not root.is_dir():
            print(f"FAIL: build dir not found: {args.build_dir}")
            return 1
        paths += collect_objects(root)
    for i in args.inputs:
        p = pathlib.Path(i).resolve()
        if not p.is_file():
            print(f"FAIL: file not found: {i}")
            return 1
        paths.append(p)
    if not paths:
        print("FAIL: no .obj file found")
        return 1

    report = audit(paths, tool, fmt, args.jobs, strict_allowlist=bool(args.build_dir), root=root)
    for f in report["findings"]:
        print(f"FINDING {f['kind']}: {f['file']} {f.get('detail', '')} {f.get('hits', '')}".rstrip())
        for s in f.get("samples", []):
            print(f"    {s}")
    print(f"audit_avx512_isa: {report['result']}  disassembler={report['disassembler']['tool']}  "
          f"objects={report['objects']} (generic={report['generic_objects']}, allow-listed AVX-512={report['allowed_avx512_objects']})  "
          f"instructions={report['instructions_parsed']}  "
          f"avx512_in_generic={report['avx512_instructions_in_generic_objects']}  "
          f"avx512_in_allowed={report['avx512_instructions_in_allowed_objects']}  findings={len(report['findings'])}")
    if args.json_out:
        out = pathlib.Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if report["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
