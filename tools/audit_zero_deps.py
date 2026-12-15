#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""20-gate dual-license (LGPL-3.0-or-later engine + MIT independent layer, Plan A) &
zero-external-dependency audit for ArcHitecture-core (Phase 24).

G1-G16: tree/license/PII/PE-import gates (Phase 23).
G17-G20: git-history cleanliness, author safety, excluded-file absence, public docs/links.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import fnmatch
import re
import socket
import struct
import subprocess
import urllib.parse

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "dist", ".venv", "venv", "data", "models"}
BINARY_EXT = {
    ".exe", ".dll", ".lib", ".a", ".o", ".obj", ".so", ".bin", ".png", ".jpg",
    ".jpeg", ".gif", ".ico", ".pdf", ".pyc", ".gguf", ".gguf_file", ".safetensors",
    ".bundle", ".zip", ".gz",
}

LGPL_RE = re.compile(r"\b(" + "L" + "GPL|" + "GP" + r"L-[0-9]|Lesser General" + " Public|" + "COPYING" + r"\.LESSER)\b", re.I)
STRATA_NS_RE = re.compile(r"\bnamespace\s+strata\b|\busing\s+namespace\s+strata\b|(?<![A-Za-z0-9_])strata::")
STRATA_INC_RE = re.compile(r'#\s*include\s+[<"]strata/')

EXT_CMAKE_RE = re.compile(
    r"\b(FetchContent|ExternalProject|ARCHI_GGML_DIR|ARCHI_BLOSC2_INCLUDE|ARCHI_BLOSC2_LIB|"
    r"ggml-cpu|ggml-base|blosc2|STRATA_HAVE_BLOSC2)\b|llama\.cpp|third_party/ggml",
    re.I,
)
EXT_HDR_INC_RE = re.compile(
    r'#\s*include\s+[<"](?:[^>"]*/)?(ggml\.h|ggml-cpu\.h|ggml-common(?:-tq)?\.h|ggml_iq_tables\.h|blosc2\.h)[>"]'
)

FORBIDDEN_PE_DLL_SUBSTR = ("ggml", "llama", "mtmd", "blosc", "zstd", "lz4", "zlib", "openblas", "mkl")
FORBIDDEN_VISION_GPU_SUBSTR = ("sycl", "ze_loader", "opencl", "level_zero", "igc", "d3d", "dxgi", "vulkan")

PII_PATTERNS = [
    ("win_user_path", re.compile(r"[A-Za-z]:[/\\]Users[/\\](?!Public\b|Default\b|YourName\b|user\b|username\b|<user>)[A-Za-z0-9._-]{2,}[/\\]", re.I)),
    ("unix_home_path", re.compile(r"(?<![A-Za-z0-9_])/home/(?!user\b|ubuntu\b|runner\b|ci\b|<user>)[A-Za-z0-9._-]{2,}/")),
    ("ssh_key_file", re.compile(r"[A-Za-z0-9._-]+_ed25519\b")),
    ("api_key_sk", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9]{20,}")),
    ("api_key_aiza", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("token_ghp", re.compile(r"ghp_[A-Za-z0-9]{36}")),
    ("private_key", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
]
_SRC_WIN_USER = re.compile(r"[A-Za-z]:[/\\]Users[/\\]([A-Za-z0-9._-]{3,})[/\\]")
_SRC_LAN_IP = re.compile(r"\b(192\.168\.(?!1\.(?:10|20|99)\b)\d{1,3}\.\d{1,3})\b")
_BANNER = re.compile(r"^\s*(?:>\s*)?(?:\*\*)?" + "INTER" + r"NAL(?:\*\*)?\s*[-:–—]")
PUBLIC_TERMS = {
    "qwen3.8", "qwen3.8-flash-next", "flash", "next", "xe", "strata", "xestrata", "architec",
    "iq3_s", "iq3", "iq4_nl", "q8_0", "q8", "mmproj", "gguf", "of", "s", "model", "name",
    "vision", "iq3-s", "gsq", "rco", "qwen", "core", "b70", "zen", "arc",
}


def is_binary(p: pathlib.Path) -> bool:
    if p.suffix.lower() in BINARY_EXT:
        return True
    try:
        with p.open("rb") as f:
            return b"\0" in f.read(4096)
    except OSError:
        return True


def strip_strings_for_code_scan(line: str) -> str:
    s = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    s = re.sub(r"'(?:\\.|[^'\\])*'", "''", s)
    idx = s.find("//")
    if idx >= 0:
        s = s[:idx]
    return s


def load_internal_terms(sources_dir: pathlib.Path | None) -> list[re.Pattern]:
    if not sources_dir or not sources_dir.is_dir():
        return []
    terms: set[str] = set()
    for p in sources_dir.rglob("*.md"):
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = txt.splitlines()
        if not any(_BANNER.search(ln) for ln in lines[:12]):
            continue
        for m in re.findall(r"`([A-Za-z0-9][A-Za-z0-9._-]{3,})`", txt):
            low = m.lower()
            if low in PUBLIC_TERMS:
                continue
            if any(c.isdigit() for c in m) and any(c.isalpha() for c in m) and ("-" in m or "_" in m):
                if not low.startswith(("ad-", "rev-", "m", "p", "v0", "v1", "v2", "q4", "q5", "q6", "q8", "iq")):
                    terms.add(m)
    return [re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", re.I) for t in sorted(terms)]


def load_dynamic_pii(sources_dir: pathlib.Path | None,
                     allowed_handles: tuple[str, ...] | list[str] = ()) -> list[tuple[str, re.Pattern]]:
    """Build simple-word PII patterns. Public handles in `allowed_handles` are excluded from the
    bare-word match only; PII_PATTERNS (win_user_path etc.) still flag local paths containing them."""
    extra: list[tuple[str, re.Pattern]] = []
    seen: set[str] = set()
    generic = {"user", "admin", "administrator", "root", "runner", "github", "public", "default", "localhost", "desktop"}
    generic |= {h.strip().lower() for h in allowed_handles if h.strip()}

    def add(lbl: str, val: str, icase: bool = True) -> None:
        k = val.lower()
        if len(val) < 4 or k in generic or k in seen:
            return
        seen.add(k)
        extra.append((lbl, re.compile(r"(?<![A-Za-z0-9])" + re.escape(val) + r"(?![A-Za-z0-9])", re.I if icase else 0)))

    for k in ("USERNAME", "USER"):
        v = os.environ.get(k, "").strip()
        if v:
            add("env_user", v)
    try:
        h = socket.gethostname().strip()
        if h:
            add("env_host", h)
    except OSError:
        pass
    if sources_dir and sources_dir.is_dir():
        for rel in ("inventory/01-tree-identity.md", "inventory/06-production-config.md", "inventory/08-fork-precheck.md"):
            p = sources_dir / rel
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            for m in _SRC_WIN_USER.finditer(txt):
                add("src_user", m.group(1))
            for m in _SRC_LAN_IP.finditer(txt):
                add("src_lan_ip", m.group(1), icase=False)
    return extra


def parse_pe_imports(exe_path: pathlib.Path) -> list[str]:
    """Pure-Python PE32+ import DLL parser (zero external tools required)."""
    data = exe_path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"Not a valid PE file: {exe_path}")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"Missing PE signature: {exe_path}")
    num_sections = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x20B:  # PE32+
        dd_off = opt_off + 112
    elif magic == 0x10B:  # PE32
        dd_off = opt_off + 96
    else:
        raise ValueError(f"Unknown PE optional header magic: 0x{magic:x}")

    import_rva, import_size = struct.unpack_from("<II", data, dd_off + 8)
    if import_rva == 0 or import_size == 0:
        return []

    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        s = sec_off + i * 40
        vsize, va, raw_size, raw_ptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((va, max(vsize, raw_size), raw_ptr, raw_size))

    def rva_to_off(rva: int) -> int | None:
        for va, span, raw_ptr, raw_size in sections:
            if va <= rva < va + span:
                off = raw_ptr + (rva - va)
                return off if off < len(data) else None
        return None

    dlls: list[str] = []
    desc_off = rva_to_off(import_rva)
    if desc_off is None:
        return []
    while desc_off + 20 <= len(data):
        orig_first, ts, fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, desc_off)
        if orig_first == 0 and ts == 0 and fwd == 0 and name_rva == 0 and first_thunk == 0:
            break
        name_off = rva_to_off(name_rva)
        if name_off is not None:
            end = data.find(b"\x00", name_off)
            if end > name_off:
                dlls.append(data[name_off:end].decode("ascii", errors="replace"))
        desc_off += 20
    return sorted(set(dlls), key=str.lower)


def origin_exempt(rel: str) -> bool:
    p = pathlib.Path(rel)
    if rel in ORIGIN_EXEMPT_PATHS or p.name in ORIGIN_EXEMPT_NAMES:
        return True
    if p.suffix.lower() in (".json", ".in", ".manifest", ".txt"):
        return True
    return False


ORIGIN_EXEMPT_NAMES = {".gitignore", ".gitattributes", "requirements.txt",
                       "COPYING", "COPYING.LESSER", "NOTICE", "LICENSE"}
ORIGIN_EXEMPT_PATHS = {"COPYING", "COPYING.LESSER", "NOTICE", "LICENSE", "own/LICENSE"}
_BAT_ORIGIN = re.compile(r"^\s*@?\s*(?:rem|::)\s*.*Origin:", re.I)

EXCLUDED_DIR_NAMES = {".agents", ".claude", "sources", "swap-test"}
EXCLUDED_FILE_NAMES = {"gemini.md", "claude.md", "agents.md"}
EXCLUDED_FILE_GLOBS = (
    "HANDOVER-*", "REPORT-*", "PLAN-*", "*.log", "*.tsv", "*.bundle",
    "*.gguf", "*.gguf_file", "*.safetensors",
)
SAFE_EMAIL_SUFFIXES = ("@users.noreply.github.com", "noreply@github.com", "noreply@anthropic.com")

REQUIRED_PUBLIC_FILES = (
    "README.md", "CHANGELOG.md", "COPYING", "COPYING.LESSER", "LICENSE", "own/LICENSE", "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "docs/BUILD.md", "docs/CLI.md", "docs/CLI.ja.md", "docs/BENCHMARKS.md", "docs/BENCHMARKS.ja.md",
    "config/architec.example.json",
    "requirements.txt", "setup.bat", "build.bat", "download_model.bat", "start.bat",
    "tools/package_release.py", "tools/build_pack.py", "tools/prepare_model.py",
    "own/serve/bpe_tokenizer.py",
)
_MD_LINK = re.compile(r"\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _git_available(repo: pathlib.Path) -> bool:
    return (repo / ".git").exists()


def _git_lines(repo: pathlib.Path, args: list[str]):
    """Stream `git -C repo <args>` output lines (decoded leniently). Yields nothing if git fails."""
    try:
        proc = subprocess.Popen(["git", "-C", str(repo)] + args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return
    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            yield raw.decode("utf-8", errors="replace").rstrip("\r\n")
    finally:
        proc.stdout.close()
        proc.wait()


def check_md_links(repo: pathlib.Path, files: list[str]) -> list[dict]:
    out: list[dict] = []
    for rel in files:
        if not rel.lower().endswith(".md"):
            continue
        base = (repo / rel).parent
        in_fence = False
        for lineno, ln in enumerate((repo / rel).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if ln.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in _MD_LINK.finditer(ln):
                tgt = m.group(1).strip()
                if not tgt or tgt.startswith("#") or _URI_SCHEME.match(tgt):
                    continue
                path_part = urllib.parse.unquote(re.split(r"[#?]", tgt, maxsplit=1)[0])
                if not path_part:
                    continue
                cand = (repo / path_part.lstrip("/")) if path_part.startswith("/") else (base / path_part)
                if not cand.exists():
                    out.append({"file": rel, "line": lineno, "kind": "broken_relative_link", "target": tgt[:120]})
    return out


STALE_NOTICE_TERMS = ("BSD-3-Clause", "c-blosc2", "oneMath", "stb_image", "rocm-device-libs")
STALE_NOTICE_FILES = ("LICENSE", "own/LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "README.md")
ATTRIBUTION_REQUIRED = ("MistVVK", "Niko1221", "The ggml authors", "ArcHitecture contributors")
OLD_FORK_AUTHORS = ("mistvvk", "niko1221")
DEFAULT_PUBLIC_HANDLES = ("rakutuki",)


def _read(repo: pathlib.Path, rel: str) -> str | None:
    p = repo / rel
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else None


def audit(repo: pathlib.Path, sources_dir: pathlib.Path | None, binaries: list[pathlib.Path],
          skip_git_history: bool = False, archive_mode: bool = False,
          allowed_public_handles: tuple[str, ...] | list[str] = DEFAULT_PUBLIC_HANDLES) -> dict:
    files: list[str] = []
    for root, dirs, fns in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith("build")]
        for fn in fns:
            p = pathlib.Path(root) / fn
            files.append(p.relative_to(repo).as_posix())
    files.sort()

    g1 = [f for f in files if f.startswith("include/strata/")]
    g2 = [f for f in files if f.startswith("own/") and "/abi/" in f]
    g3 = [f for f in files if f.startswith("src/") or f.startswith("tests/legacy_")]

    # G4: dual-license (LGPL-3.0-or-later engine + MIT independent layer) completeness
    g4: list[dict] = []
    for rf in ("COPYING", "COPYING.LESSER", "LICENSE", "own/LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        if not (repo / rf).is_file():
            g4.append({"file": rf, "kind": "missing_license_file"})
    t = _read(repo, "COPYING")
    if t is not None and "GNU GENERAL PUBLIC LICENSE" not in t:
        g4.append({"file": "COPYING", "kind": "not_gpl_text"})
    t = _read(repo, "COPYING.LESSER")
    if t is not None and "GNU LESSER GENERAL PUBLIC LICENSE" not in t:
        g4.append({"file": "COPYING.LESSER", "kind": "not_lgpl_text"})
    t = _read(repo, "LICENSE")
    if t is not None:
        if "LGPL-3.0-or-later" not in t and "GNU Lesser General Public License" not in t:
            g4.append({"file": "LICENSE", "kind": "missing_lgpl_declaration"})
        if "section 7" not in t.lower():
            g4.append({"file": "LICENSE", "kind": "missing_section7_additional_permission"})
    t = _read(repo, "own/LICENSE")
    if t is not None and "MIT License" not in t:
        g4.append({"file": "own/LICENSE", "kind": "missing_mit_text"})
    for rf in ("NOTICE", "THIRD_PARTY_NOTICES.md"):
        t = _read(repo, rf)
        if t is None:
            continue
        for term in ATTRIBUTION_REQUIRED:
            if term not in t:
                g4.append({"file": rf, "kind": "missing_attribution", "term": term})

    # G5: license notices consistent (no stale notices of removed deps; BUILD.json.in license metadata)
    g5: list[dict] = []
    for rf in STALE_NOTICE_FILES:
        t = _read(repo, rf)
        if t is None:
            continue
        for lineno, ln in enumerate(t.splitlines(), 1):
            for term in STALE_NOTICE_TERMS:
                if term in ln:
                    g5.append({"file": rf, "line": lineno, "kind": "stale_notice", "term": term})
    bjt = _read(repo, "cmake/BUILD.json.in")
    if bjt is None:
        g5.append({"file": "cmake/BUILD.json.in", "kind": "missing_build_json_in"})
    else:
        if not re.search(r'"license"\s*:\s*"[^"]*LGPL-3\.0-or-later AND MIT', bjt):
            g5.append({"file": "cmake/BUILD.json.in", "kind": "license_field_not_dual"})
        if not re.search(r'"external_libraries"\s*:\s*[^,\n]*"?none"?', bjt):
            g5.append({"file": "cmake/BUILD.json.in", "kind": "external_libraries_not_none"})
    g6: list[dict] = []
    g7: list[dict] = []
    g8: list[dict] = []
    g9: list[dict] = []
    g13: list[dict] = []

    dyn_pii = load_dynamic_pii(sources_dir, allowed_public_handles)
    all_pii = PII_PATTERNS + dyn_pii
    int_pats = load_internal_terms(sources_dir)

    text_checked = 0
    origin_checked = 0
    for rel in files:
        p = repo / rel
        if is_binary(p):
            continue
        text_checked += 1
        txt = p.read_text(encoding="utf-8", errors="replace")
        lines = txt.splitlines()

        if not origin_exempt(rel):
            origin_checked += 1
            if rel.lower().endswith((".bat", ".cmd")):
                ok_origin = any(_BAT_ORIGIN.search(ln) for ln in lines[:5])
            else:
                ok_origin = any("Origin:" in ln for ln in lines[:5])
            if not ok_origin:
                g7.append({"file": rel, "kind": "missing_origin"})

        for lineno, ln in enumerate(lines, 1):
            if p.suffix.lower() in (".hpp", ".h", ".cpp", ".inl", ".c"):
                if STRATA_INC_RE.search(ln):
                    g6.append({"file": rel, "line": lineno, "kind": "strata_include"})
                code = strip_strings_for_code_scan(ln)
                if STRATA_NS_RE.search(code):
                    g6.append({"file": rel, "line": lineno, "kind": "strata_namespace"})
                if EXT_HDR_INC_RE.search(ln):
                    g13.append({"file": rel, "line": lineno, "text": ln.strip()[:120]})
            for pat_name, pat in all_pii:
                if pat.search(ln):
                    g8.append({"file": rel, "line": lineno, "kind": pat_name})
            for ipat in int_pats:
                if ipat.search(ln):
                    g9.append({"file": rel, "line": lineno, "kind": "internal_term"})

    # G10: clean git history
    g10: list[dict] = []
    git_commits = 0
    has_git = _git_available(repo)
    skip_hist = skip_git_history or (archive_mode and not has_git)
    if skip_hist:
        pass
    elif not has_git:
        g10.append({"kind": "not_a_git_repo"})
    else:
        r = subprocess.run(["git", "-C", str(repo), "rev-list", "--count", "--all"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip().isdigit():
            git_commits = int(r.stdout.strip())
            # Original upstream fork had 2,000+ commits; 500 catches any accidental fork import while
            # allowing normal multi-wave development history on ArcHitecture-core.
            if git_commits > 500:
                g10.append({"kind": "too_many_commits_possible_fork", "count": git_commits})
        # Plan A: mentions of XeStrata in commit messages are fine; only fork authors (%an) are flagged.
        r2 = subprocess.run(["git", "-C", str(repo), "log", "--format=%an", "--all"], capture_output=True, text=True)
        for ln in r2.stdout.splitlines():
            if any(bad in ln.lower() for bad in OLD_FORK_AUTHORS):
                g10.append({"kind": "fork_author_in_history", "author": ln[:40]})

    # G11: third_party/ absent (zero vendored third-party directories)
    g11 = [f for f in files if f.startswith("third_party/")]

    # G12: CMakeLists.txt has zero FetchContent / external ggml / blosc2 directives
    g12: list[dict] = []
    cm = repo / "CMakeLists.txt"
    if not cm.is_file():
        g12.append({"file": "CMakeLists.txt", "kind": "missing_cmakelists"})
    else:
        for lineno, ln in enumerate(cm.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            code = ln.split("#", 1)[0]
            if EXT_CMAKE_RE.search(code):
                g12.append({"file": "CMakeLists.txt", "line": lineno, "text": code.strip()[:120]})

    # G14: GGUF spec constant table strictly isolated to 1 data-only header, zero duplicate ggml_iq_tables.h
    g14: list[dict] = []
    if "own/kernels/ggml_iq_tables.h" in files:
        g14.append({"file": "own/kernels/ggml_iq_tables.h", "kind": "duplicate_codebook_header"})
    if "own/runtime/conv_disk_blosc2_b70.hpp" in files:
        g14.append({"file": "own/runtime/conv_disk_blosc2_b70.hpp", "kind": "legacy_blosc2_header"})
    spec_hdr = repo / "own/kernels/iq_ggml_grids_mit.hpp"
    if not spec_hdr.is_file():
        g14.append({"file": "own/kernels/iq_ggml_grids_mit.hpp", "kind": "missing_gguf_spec_table_header"})
    else:
        stxt = spec_hdr.read_text(encoding="utf-8", errors="replace")
        # Must be pure data/struct definitions (no function bodies, no external lib calls)
        if re.search(r"\b(ggml_cpu_init|ggml_get_type_traits|blosc2_)\b", stxt):
            g14.append({"file": "own/kernels/iq_ggml_grids_mit.hpp", "kind": "external_impl_call_in_spec_table"})
        if re.search(r"\b(for|while)\s*\(", stxt):
            g14.append({"file": "own/kernels/iq_ggml_grids_mit.hpp", "kind": "control_flow_in_spec_table"})

    # G15: PE Import cleanliness for built executables
    g15: list[dict] = []
    pe_report: dict[str, list[str]] = {}
    for b in binaries:
        if not b.is_file():
            g15.append({"binary": str(b), "kind": "missing_binary"})
            continue
        dlls = parse_pe_imports(b)
        pe_report[b.name] = dlls
        is_vision = "vision" in b.name.lower()
        is_launcher = "launcher" in b.name.lower()
        for dll in dlls:
            low = dll.lower()
            if any(bad in low for bad in FORBIDDEN_PE_DLL_SUBSTR):
                g15.append({"binary": b.name, "dll": dll, "kind": "forbidden_external_dll"})
            if (is_vision or is_launcher) and any(bad in low for bad in FORBIDDEN_VISION_GPU_SUBSTR):
                g15.append({"binary": b.name, "dll": dll, "kind": "forbidden_gpu_dll_in_cpu_binary"})

    # G16: Offline reproducible build metadata / self-contained notices
    g16: list[dict] = []
    bjin = repo / "cmake/BUILD.json.in"
    if not bjin.is_file():
        g16.append({"file": "cmake/BUILD.json.in", "kind": "missing_build_json_in"})
    else:
        bj = bjin.read_text(encoding="utf-8", errors="replace")
        if "external_libraries" not in bj:
            g16.append({"file": "cmake/BUILD.json.in", "kind": "missing_external_libraries_field"})
    tpn = repo / "THIRD_PARTY_NOTICES.md"
    if tpn.is_file():
        ttxt = tpn.read_text(encoding="utf-8", errors="replace")
        if "BSD-3-Clause" in ttxt or "c-blosc2" in ttxt:
            g16.append({"file": "THIRD_PARTY_NOTICES.md", "kind": "stale_blosc2_notice"})

    # G17: git history (messages + full diffs) free of PII / LAN IP / copyleft-license mentions / internal terms
    g17: list[dict] = []
    g17_seen: set[tuple[str, str]] = set()
    g18: list[dict] = []
    authors: list[str] = []
    if not skip_hist:
        if not has_git:
            g17.append({"kind": "not_a_git_repo"})
            g18.append({"kind": "not_a_git_repo"})
        else:
            checks: list[tuple[str, re.Pattern]] = list(all_pii) + [("lan_ip", _SRC_LAN_IP)]
            checks += [("internal_term", ip) for ip in int_pats]
            cur = ""
            for ln in _git_lines(repo, ["log", "-p", "--all", "--no-color", "--no-ext-diff"]):
                if ln.startswith("commit ") and re.fullmatch(r"commit [0-9a-f]{40}.*", ln):
                    cur = ln[7:19]
                    continue
                for kind, pat in checks:
                    if (cur, kind) not in g17_seen and pat.search(ln):
                        g17_seen.add((cur, kind))
                        g17.append({"commit": cur, "kind": kind})
            seen_auth: set[str] = set()
            for ln in _git_lines(repo, ["log", "--format=%H|%an|%ae|%cn|%ce", "--all"]):
                parts = ln.split("|")
                if len(parts) < 5:
                    continue
                commit = parts[0][:12]
                for name, email in ((parts[1], parts[2]), (parts[3], parts[4])):
                    ident = f"{name} <{email}>"
                    if ident not in seen_auth:
                        seen_auth.add(ident)
                        authors.append(ident)
                    for kind, pat in list(dyn_pii) + [("win_user_path", PII_PATTERNS[0][1])]:
                        if pat.search(name) or pat.search(email):
                            g18.append({"commit": commit, "kind": kind})
                    if not email.lower().endswith(SAFE_EMAIL_SUFFIXES):
                        g18.append({"commit": commit, "kind": "non_noreply_email"})
            authors.sort()

    # G19: files that must never ship publicly
    g19: list[dict] = []
    for f in files:
        parts = f.split("/")
        base = parts[-1]
        if any(d in EXCLUDED_DIR_NAMES for d in parts[:-1]):
            g19.append({"file": f, "kind": "excluded_dir"})
        elif base.lower() in EXCLUDED_FILE_NAMES or any(fnmatch.fnmatchcase(base, g) for g in EXCLUDED_FILE_GLOBS):
            g19.append({"file": f, "kind": "excluded_file"})

    # G20: required public docs, example config JSON, md relative links
    g20: list[dict] = []
    for rf in REQUIRED_PUBLIC_FILES:
        if not (repo / rf).is_file():
            g20.append({"file": rf, "kind": "missing_required_public_file"})
    cfgp = repo / "config/architec.example.json"
    if cfgp.is_file():
        try:
            json.loads(cfgp.read_text(encoding="utf-8-sig"))
        except ValueError as e:
            g20.append({"file": "config/architec.example.json", "kind": "invalid_json", "detail": str(e)[:80]})
    g20.extend(check_md_links(repo, files))

    def _hist_gate(findings: list[dict], **extra) -> dict:
        if skip_hist:
            return {"status": "skip", "count": 0, "findings": [], "note": "git history not available/skipped", **extra}
        return {"status": "pass" if not findings else "fail", "count": len(findings), "findings": findings[:20], **extra}

    gates = {
        "G1_no_include_strata": {"status": "pass" if not g1 else "fail", "count": len(g1), "findings": g1[:20]},
        "G2_no_own_abi": {"status": "pass" if not g2 else "fail", "count": len(g2), "findings": g2[:20]},
        "G3_no_src_or_legacy": {"status": "pass" if not g3 else "fail", "count": len(g3), "findings": g3[:20]},
        "G4_dual_license_complete": {"status": "pass" if not g4 else "fail", "count": len(g4), "findings": g4[:20]},
        "G5_license_notices_consistent": {"status": "pass" if not g5 else "fail", "count": len(g5), "findings": g5[:30]},
        "G6_zero_strata_ns_inc": {"status": "pass" if not g6 else "fail", "count": len(g6), "findings": g6[:30]},
        "G7_origin_tags_100pct": {"status": "pass" if not g7 else "fail", "count": len(g7), "checked": origin_checked, "findings": g7[:20]},
        "G8_zero_pii_secrets": {"status": "pass" if not g8 else "fail", "count": len(g8), "findings": g8[:20]},
        "G9_zero_internal_terms": {"status": "pass" if not g9 else "fail", "count": len(g9), "findings": g9[:20]},
        "G10_clean_git_history": _hist_gate(g10, commits=git_commits),
        "G11_zero_third_party_dir": {"status": "pass" if not g11 else "fail", "count": len(g11), "findings": g11[:20]},
        "G12_zero_fetchcontent_external": {"status": "pass" if not g12 else "fail", "count": len(g12), "findings": g12[:20]},
        "G13_zero_ggml_blosc_includes": {"status": "pass" if not g13 else "fail", "count": len(g13), "findings": g13[:20]},
        "G14_spec_tables_separated": {"status": "pass" if not g14 else "fail", "count": len(g14), "findings": g14[:20]},
        "G15_pe_imports_clean": {"status": "pass" if not g15 else "fail", "count": len(g15), "checked_binaries": pe_report, "findings": g15[:20]},
        "G16_offline_repro_manifest": {"status": "pass" if not g16 else "fail", "count": len(g16), "findings": g16[:20]},
        "G17_git_history_clean": _hist_gate(g17),
        "G18_git_authors_safe": _hist_gate(g18, authors=authors),
        "G19_excluded_files_absent": {"status": "pass" if not g19 else "fail", "count": len(g19), "findings": g19[:20]},
        "G20_public_docs_and_links": {"status": "pass" if not g20 else "fail", "count": len(g20), "findings": g20[:30]},
    }
    all_pass = all(v["status"] in ("pass", "skip") for v in gates.values())
    total_findings = sum(v["count"] for v in gates.values())
    return {
        "repo": str(repo),
        "total_files": len(files),
        "text_files_scanned": text_checked,
        "archive_mode": archive_mode,
        "git_history_skipped": skip_hist,
        "all_pass": all_pass,
        "total_findings": total_findings,
        "gates": gates,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--internal-sources-dir", default="")
    ap.add_argument("--binary", action="append", default=[], help="PE executable path(s) to inspect for G15")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--skip-git-history", action="store_true", help="skip G10/G17/G18 (git history gates)")
    ap.add_argument("--archive-mode", action="store_true", help="clean git-archive tree: skip G10/G17/G18 when .git is absent")
    ap.add_argument("--allowed-public-handle", action="append", default=None,
                    help="public handle(s) exempt from bare-word PII match (default: rakutuki); local paths stay forbidden")
    args = ap.parse_args()

    src_dir = pathlib.Path(args.internal_sources_dir) if args.internal_sources_dir else None
    bins = [pathlib.Path(b) for b in args.binary]
    handles = args.allowed_public_handle if args.allowed_public_handle else list(DEFAULT_PUBLIC_HANDLES)
    res = audit(pathlib.Path(args.repo), src_dir, bins, args.skip_git_history, args.archive_mode, handles)
    if args.json_out:
        out_p = pathlib.Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(f"=== ArcHitecture-core 20-Gate Zero-External-Deps Audit: {'PASS' if res['all_pass'] else 'FAIL'} (findings={res['total_findings']}, files={res['total_files']}) ===")
    for k, v in res["gates"].items():
        print(f"  {k:32s}: {v['status'].upper():4s} (count={v['count']})")
        if v["count"] > 0:
            for f in v["findings"][:5]:
                print(f"    -> {f}")
    if res["gates"]["G15_pe_imports_clean"]["checked_binaries"]:
        print("  PE Imports:")
        for bn, dlls in res["gates"]["G15_pe_imports_clean"]["checked_binaries"].items():
            print(f"    {bn}: {', '.join(dlls)}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
