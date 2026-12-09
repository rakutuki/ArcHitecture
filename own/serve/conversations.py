# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Saved-conversation (--conversation-save) listing / deletion for /v1/conversations. stdlib only."""
import os
import re
import shutil
from pathlib import Path

_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_MAGIC = b"ACZ1"


def is_valid_session_id(session_id):
    return (isinstance(session_id, str) and session_id not in (".", "..")
            and _ID_RE.match(session_id) is not None)


def _is_link(p):
    try:
        if p.is_symlink():
            return True
        st = os.lstat(p)
        return bool(getattr(st, "st_file_attributes", 0) & 0x400)   # FILE_ATTRIBUTE_REPARSE_POINT
    except OSError:
        return True


def _acz1_file(p):
    if p.name.lower().endswith(".acz1"):
        return True
    try:
        with open(p, "rb") as f:
            return f.read(4) == _MAGIC
    except OSError:
        return False


def _scan_entry(p):
    """-> (kind, files, bytes, mtime, compressed) or None."""
    try:
        st = p.stat()
        if p.is_file():
            return "file", 1, st.st_size, st.st_mtime, _acz1_file(p)
        if not p.is_dir():
            return None
        files, size, mt, comp = 0, 0, st.st_mtime, False
        for dp, dns, fns in os.walk(p):
            dns[:] = [d for d in dns if not _is_link(Path(dp) / d)]
            for fn in fns:
                fp = Path(dp) / fn
                if _is_link(fp):
                    continue
                try:
                    fs = fp.stat()
                except OSError:
                    continue
                files += 1
                size += fs.st_size
                mt = max(mt, fs.st_mtime)
                if not comp:
                    comp = _acz1_file(fp)
        return "dir", files, size, mt, comp
    except OSError:
        return None


def list_conversations(conv_dir):
    if not conv_dir:
        return {"enabled": False, "dir": None, "count": 0, "total_bytes": 0, "total_mib": 0.0, "items": []}
    root = Path(conv_dir)
    empty = {"enabled": True, "dir": str(conv_dir), "count": 0, "total_bytes": 0, "total_mib": 0.0, "items": []}
    if not root.is_dir():
        return empty
    items, total = [], 0
    try:
        children = sorted(root.iterdir())
    except OSError:
        return empty
    for p in children:
        if _is_link(p):
            continue
        r = _scan_entry(p)
        if r is None:
            continue
        kind, files, size, mt, comp = r
        total += size
        items.append({"id": p.name, "kind": kind, "files": files, "bytes": size,
                      "mib": round(size / (1024 * 1024), 3), "mtime": mt, "compressed": comp})
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {"enabled": True, "dir": str(conv_dir), "count": len(items), "total_bytes": total,
            "total_mib": round(total / (1024 * 1024), 3), "items": items}


def summarize_conversations(conv_dir):
    d = list_conversations(conv_dir)
    return {"enabled": d["enabled"], "count": d["count"], "total_mib": d["total_mib"]}


def delete_conversation(conv_dir, session_id):
    if not conv_dir:
        raise ValueError("conversation_save is disabled")
    if not is_valid_session_id(session_id):
        raise ValueError("invalid conversation id")
    root = Path(conv_dir)
    if not root.is_dir():
        return {"deleted": False, "not_found": True, "id": session_id}
    root_r = root.resolve()
    raw = root / session_id
    if _is_link(raw) or raw.resolve().parent != root_r:
        if not os.path.lexists(raw):
            return {"deleted": False, "not_found": True, "id": session_id}
        raise ValueError("invalid conversation id")
    target = raw.resolve()
    if not target.exists():
        return {"deleted": False, "not_found": True, "id": session_id}
    r = _scan_entry(target)
    freed = r[2] if r else 0
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    return {"deleted": True, "id": session_id, "freed_bytes": freed}
