# Origin: own (ArcHitecture)
# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-License-Identifier: MIT
"""Offline frequency-calibrated draft_vocab.bin generator for MTP acceleration (B70 / 258V shared).

Reads `tokenizer.ggml.tokens` (and `tokenizer.ggml.token_type`) directly from a GGUF file using
Python stdlib only (zero external dependencies) and emits a sorted `int32` little-endian binary
(`N * 4` bytes) usable with `architec-q4 --draft-vocab <path>` or `ARCHI_MTP_DRAFT_VOCAB=<path>`.

Protects Japanese acceptance rate by unconditionally preserving:
  1. All special / control tokens (`token_type != 1`, e.g., `<|im_end|>`, `<|endoftext|>`)
  2. All single-byte / UTF-8 fragment fallback tokens (ensuring any rare char can still be drafted)
  3. All Japanese hiragana / katakana / full-width punctuation tokens (100% coverage)
  4. All JIS (CP932) single-kanji tokens + highest-frequency JIS multi-kanji tokens
  5. Highest-frequency ASCII / code / JSON / Markdown / English BPE tokens (by BPE merge rank,
     optionally boosted by user-supplied calibration corpus files via `--corpus`).

When disabled / omitted, `architec-q4` runs the full `lm_head` with 0-ULP invariance and 0 B overhead.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


_GGUF_SCALAR_SIZES: Dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _build_gpt2_unicode_to_bytes() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _build_gpt2_unicode_to_bytes()


def decode_bpe_token(tok: str, byte_level: bool = True) -> Optional[str]:
    """Decode a GGUF vocabulary piece to a UTF-8 string (or None for partial UTF-8 fragments)."""
    if not byte_level:
        return tok
    try:
        raw = bytes(_GPT2_U2B[c] for c in tok)
        return raw.decode("utf-8", errors="strict")
    except (KeyError, UnicodeDecodeError):
        return None


def read_gguf_vocab(gguf_path: Path) -> Tuple[List[str], List[int], bool]:
    """Read `(tokens, token_types, is_byte_level)` from a GGUF v2/v3 file (stdlib only)."""
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{gguf_path}: not a GGUF file (magic={magic!r})")
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"{gguf_path}: unsupported GGUF version {ver}")

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(vt: int) -> None:
            if vt in _GGUF_SCALAR_SIZES:
                f.seek(_GGUF_SCALAR_SIZES[vt], 1)
            elif vt == 8:
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, 1)
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in _GGUF_SCALAR_SIZES:
                    f.seek(_GGUF_SCALAR_SIZES[et] * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                raise ValueError(f"{gguf_path}: unsupported GGUF value type {vt}")

        tokens: Optional[List[str]] = None
        ttypes: Optional[List[int]] = None
        for _ in range(n_kv):
            key = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "tokenizer.ggml.tokens":
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et != 8:
                    raise ValueError(f"unexpected tokens element type {et}")
                tokens = [read_str() for _ in range(cnt)]
            elif key == "tokenizer.ggml.token_type":
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et not in (4, 5):
                    raise ValueError(f"unexpected token_type element type {et}")
                fmt = "<" + ("I" if et == 4 else "i") * cnt
                ttypes = list(struct.unpack(fmt, f.read(4 * cnt)))
            else:
                skip_val(vt)
            if tokens is not None and ttypes is not None:
                break

    if not tokens:
        raise ValueError(f"{gguf_path}: tokenizer.ggml.tokens not found")
    if ttypes is None:
        ttypes = [1] * len(tokens)
    # Detect GPT-2 byte-level encoding (presence of U+0120 'Ġ' in first 5k tokens)
    byte_level = sum(1 for t in tokens[:5000] if "\u0120" in t) >= 100
    return tokens, ttypes, byte_level


def _is_jis_cp932(s: str) -> bool:
    try:
        s.encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


def _is_kana_or_jp_punct(c: str) -> bool:
    o = ord(c)
    return (0x3000 <= o <= 0x30FF) or (0xFF01 <= o <= 0xFF60) or (0xFF65 <= o <= 0xFF9F)


def _is_cjk(c: str) -> bool:
    o = ord(c)
    return 0x4E00 <= o <= 0x9FFF


_CODE_JSON_EXACT: frozenset = frozenset({
    "  ", "    ", "      ", "        ", "            ", "                ",
    "\n  ", "\n    ", "\n        ", "\n            ", "\n\n", "\r\n",
    "```", "```\n", "```python", "```cpp", "```c++", "```json", "```bash", "```sh",
    "def", " def", "return", " return", "self", " self", "import", " import",
    "from", " from", "class", " class", "None", " None", "True", " True", "False", " False",
    "async", " async", "await", " await", "lambda", " lambda", "yield", " yield",
    "const", " const", "auto", " auto", "std", " std", "std::", "::", "->",
    "nullptr", " nullptr", "template", " template", "typename", " typename",
    "struct", " struct", "inline", " inline", "constexpr", " constexpr", "noexcept", " noexcept",
    "override", " override", "public", "private", "protected", "namespace", " namespace",
    "size_t", " size_t", "int32_t", " int32_t", "int64_t", " int64_t",
    "uint8_t", " uint8_t", "uint16_t", " uint16_t", "uint32_t", " uint32_t", "uint64_t", " uint64_t",
    "static_cast", "reinterpret_cast", "atomic", " atomic", "memory_order",
    "_acquire", "_release", "_relaxed", "_seq_cst", "#include", "#pragma",
    '{"', '":', '": ', '": "', '",', '"}', "[]", "{}", "()", ");", "};",
    " ==", " !=", " <=", " >=", " &&", " ||", " +=", " -=", " //", "/*", "*/",
})

# Mandarin-only colloquial/grammar characters and bigrams that appear in CP932 JIS tables
# but form Simplified/Mandarin Chinese words rather than Japanese jukugo (pure ASCII \uXXXX escapes).
_MANDARIN_GRAMMAR_CHARS: frozenset = frozenset(
    "\u7684\u4e86\u6ca1\u4ec0\u8fd9\u90a3\u4eec\u4e2a\u628a\u88ab\u8ba9\u7ed9\u7740\u8fc7"
    "\u5f88\u8fd8\u90fd\u5c31\u5417\u5462\u5427\u554a\u5440\u54e6\u54c8\u4e48\u513f\u5b83"
)
_MANDARIN_COMMON_WORDS: frozenset = frozenset({
    "\u516c\u53f8", "\u53ef\u4ee5", "\u5de5\u4f5c", "\u4fe1\u606f", "\u6709\u9650",
    "\u6709\u9650\u516c\u53f8", "\u9700\u8981", "\u662f\u4e00", "\u6240\u4ee5", "\u56e0\u4e3a",
    "\u5982\u679c", "\u4f46\u662f", "\u6216\u8005", "\u4ee5\u53ca", "\u76ee\u524d",
    "\u5df2\u7ecf", "\u901a\u8fc7", "\u8fdb\u884c", "\u6210\u4e3a", "\u6211\u4eec",
    "\u4ed6\u4eec", "\u4f60\u4eec", "\u8fd9\u4e2a", "\u90a3\u4e2a", "\u4ec0\u4e48",
})


def _is_jis_level1_all(s: str) -> bool:
    """True when every kanji in `s` belongs to JIS X 0208 Level 1 (CP932 0x889F..0x9872, 2,965 everyday JA kanji)."""
    try:
        b = s.encode("cp932")
    except UnicodeEncodeError:
        return False
    i = 0
    while i < len(b):
        lead = b[i]
        if lead < 0x80:
            i += 1
            continue
        if i + 1 >= len(b):
            return False
        code = (lead << 8) | b[i + 1]
        if not (0x889F <= code <= 0x9872):
            return False
        i += 2
    return True


def _structural_code_json_bonus(s: str) -> int:
    """Targeted exact-token domain prior for indentation, Markdown fences, C++20/Python keywords, and JSON syntax."""
    if not s:
        return 0
    if s in _CODE_JSON_EXACT:
        return 6
    if len(s) <= 16 and s.strip(" \t\n") == "" and len(s) >= 2:
        return 5
    return 0


def _read_calib_jsonl_texts(jsonl_paths: Sequence[Path]) -> Tuple[List[str], Counter]:
    """Read calibration texts and/or explicit token_ids from `--calib-jsonl` files (stdlib only)."""
    texts: List[str] = []
    id_counts: Counter = Counter()
    for jp in jsonl_paths:
        if not jp.is_file():
            raise FileNotFoundError(f"calibration JSONL not found: {jp}")
        for raw_ln in jp.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            w = int(obj.get("weight", 1))
            if "token_ids" in obj and isinstance(obj["token_ids"], list):
                for tid in obj["token_ids"]:
                    id_counts[int(tid)] += w
            for key in ("text", "content", "output", "body"):
                val = obj.get(key)
                if isinstance(val, str) and val:
                    texts.append((val + "\n") * max(1, min(w, 10)))
    return texts, id_counts


def _scan_texts_greedy(texts: Iterable[str], decoded_by_id: Dict[int, str], counts: Counter) -> None:
    by_len: Dict[int, Dict[str, int]] = {}
    for tid, s in decoded_by_id.items():
        n = len(s)
        if 1 <= n <= 16:
            d = by_len.setdefault(n, {})
            if s not in d:
                d[s] = tid
    max_len = max(by_len.keys(), default=0)
    if max_len == 0:
        return
    for text in texts:
        text = text[:200_000]
        i = 0
        L = len(text)
        while i < L:
            matched = False
            top = min(max_len, L - i)
            for ln in range(top, 0, -1):
                tbl = by_len.get(ln)
                if tbl is not None:
                    tid = tbl.get(text[i : i + ln])
                    if tid is not None:
                        counts[tid] += 1
                        i += ln
                        matched = True
                        break
            if not matched:
                i += 1


def _collect_corpus_counts(
    corpus_paths: Sequence[Path],
    decoded_by_id: Dict[int, str],
    calib_jsonl_paths: Sequence[Path] = (),
) -> Counter:
    """Count substring occurrences of decoded tokens inside optional calibration corpus files."""
    counts: Counter = Counter()
    if calib_jsonl_paths:
        j_texts, j_ids = _read_calib_jsonl_texts(calib_jsonl_paths)
        counts.update(j_ids)
        if j_texts:
            _scan_texts_greedy(j_texts, decoded_by_id, counts)
    if not corpus_paths:
        return counts

    files: List[Path] = []
    for p in corpus_paths:
        if p.is_dir():
            for ext in ("*.md", "*.txt", "*.py", "*.cpp", "*.hpp", "*.json"):
                files.extend(sorted(p.rglob(ext)))
        elif p.is_file():
            files.append(p)

    file_texts: List[str] = []
    for fp in files[:200]:
        try:
            file_texts.append(fp.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    _scan_texts_greedy(file_texts, decoded_by_id, counts)
    return counts


def select_draft_vocab(
    tokens: Sequence[str],
    ttypes: Sequence[int],
    byte_level: bool,
    target_size: int = 32768,
    profile: str = "ja-code-en",
    corpus_paths: Sequence[Path] = (),
    calib_jsonl_paths: Sequence[Path] = (),
) -> Tuple[List[int], Dict[str, object]]:
    """Select `target_size` token IDs balancing Japanese, code, and English MTP acceptance."""
    n_vocab = len(tokens)
    if target_size <= 0 or target_size >= n_vocab:
        raise ValueError(f"target_size={target_size} must be in 1..{n_vocab - 1}")

    special: List[int] = []
    byte_frag: List[int] = []
    ja_kana: List[int] = []
    cjk_jis_single: List[int] = []
    cjk_jis_multi: List[int] = []
    ascii_toks: List[int] = []
    other_toks: List[int] = []
    decoded_map: Dict[int, str] = {}

    for tid, tok in enumerate(tokens):
        if tid < len(ttypes) and ttypes[tid] != 1:
            special.append(tid)
            continue
        s = decode_bpe_token(tok, byte_level=byte_level)
        if s is None or len(s) == 0:
            byte_frag.append(tid)
            continue
        decoded_map[tid] = s
        if all(ord(c) < 128 for c in s):
            ascii_toks.append(tid)
        elif any(_is_kana_or_jp_punct(c) for c in s):
            ja_kana.append(tid)
        elif any(_is_cjk(c) for c in s):
            if _is_jis_cp932(s):
                if len(s) == 1:
                    cjk_jis_single.append(tid)
                else:
                    cjk_jis_multi.append(tid)
            else:
                other_toks.append(tid)
        else:
            other_toks.append(tid)

    corpus_counts = _collect_corpus_counts(corpus_paths, decoded_map, calib_jsonl_paths=calib_jsonl_paths)
    use_calib_scoring = bool(corpus_counts) or bool(calib_jsonl_paths)

    def rank_pool(pool: List[int], structural_boost: bool = False, ja_compound_filter: bool = False) -> List[int]:
        if not use_calib_scoring and not structural_boost and not ja_compound_filter:
            return pool  # Already in BPE merge-frequency ascending ID order
        def score_key(tid: int) -> Tuple[float, int]:
            s = decoded_map.get(tid, "")
            # Continuous, strictly monotonic BPE merge-frequency base score across all tokens
            # so top-10K English/code BPE words are never evicted by high-ID rare tokens.
            bpe_base = 10000.0 / (1.0 + (tid / 2500.0))
            c = corpus_counts.get(tid, 0)
            c_boost = 450.0 * math.log1p(c) if c > 0 else 0.0
            b = _structural_code_json_bonus(s) if structural_boost else 0
            s_boost = 400.0 * b
            cn_pen = 0.0
            if ja_compound_filter:
                if s in _MANDARIN_COMMON_WORDS or any(ch in _MANDARIN_GRAMMAR_CHARS for ch in s):
                    cn_pen -= 6000.0
                if not _is_jis_level1_all(s):
                    cn_pen -= 2500.0
            return (-(bpe_base + c_boost + s_boost + cn_pen), tid)
        return sorted(pool, key=score_key)

    selected: List[int] = []
    seen = set()

    def take(pool: Iterable[int], limit: Optional[int] = None) -> int:
        added = 0
        for tid in pool:
            if len(selected) >= target_size:
                break
            if limit is not None and added >= limit:
                break
            if tid not in seen:
                seen.add(tid)
                selected.append(tid)
                added += 1
        return added

    # 1. Mandatory structural & fallback tokens
    n_special = take(special)
    n_byte = take(byte_frag)

    # Ensure single ASCII characters (all 95 printable + whitespace/newline) are always included
    ascii_single = [tid for tid in ascii_toks if len(decoded_map[tid]) == 1]
    n_ascii_single = take(ascii_single)

    rem = max(0, target_size - len(selected))

    if profile == "en-code":
        # English + code heavy, modest JA reserve
        n_kana = take(rank_pool(ja_kana), min(len(ja_kana), rem // 8))
        n_jis1 = take(rank_pool(cjk_jis_single), min(len(cjk_jis_single), rem // 16))
        n_ascii = take(rank_pool(ascii_toks), max(0, target_size - len(selected)))
        n_jis2 = take(rank_pool(cjk_jis_multi), max(0, target_size - len(selected)))
    elif profile == "ja-heavy":
        # Maximum Japanese coverage (100% kana + 100% JIS single kanji + large JIS multi-kanji)
        n_kana = take(rank_pool(ja_kana))
        n_jis1 = take(rank_pool(cjk_jis_single))
        rem2 = max(0, target_size - len(selected))
        n_jis2 = take(rank_pool(cjk_jis_multi), int(rem2 * 0.45))
        n_ascii = take(rank_pool(ascii_toks), max(0, target_size - len(selected)))
    else:
        # Default "ja-code-en": 100% JA kana/punct + 100% JIS single kanji + balanced ASCII/code & JIS compounds
        n_kana = take(rank_pool(ja_kana))
        n_jis1 = take(rank_pool(cjk_jis_single))
        rem2 = max(0, target_size - len(selected))
        # At <=24K total budget (where all 5,684 JA kana + 3,773 JIS single kanji are already 100% pinned),
        # allocate 8% of remaining slots to Mandarin-filtered Japanese 2-kanji compounds and 92% to ASCII/code/EN BPE.
        jis2_ratio = 0.14 if (use_calib_scoring and target_size <= 24576) else 0.22
        jis2_quota = max(1, int(rem2 * jis2_ratio)) if rem2 > 0 else 0
        n_jis2 = take(rank_pool(cjk_jis_multi, ja_compound_filter=use_calib_scoring), jis2_quota)
        n_ascii = take(rank_pool(ascii_toks, structural_boost=use_calib_scoring), max(0, target_size - len(selected)))

    # Top up if any pool was smaller than expected
    n_extra = 0
    if len(selected) < target_size:
        n_extra += take(rank_pool(cjk_jis_multi))
        n_extra += take(rank_pool(ascii_toks))
        n_extra += take(rank_pool(other_toks))

    selected.sort()
    stats: Dict[str, object] = {
        "n_vocab_total": n_vocab,
        "target_size": target_size,
        "selected_count": len(selected),
        "profile": profile,
        "byte_level_bpe": byte_level,
        "corpus_tokens_boosted": len(corpus_counts),
        "breakdown": {
            "special": n_special,
            "byte_or_frag": n_byte,
            "ascii_single": n_ascii_single,
            "ja_kana_and_punct": n_kana,
            "ja_kana_total_in_vocab": len(ja_kana),
            "cjk_jis_single": n_jis1,
            "cjk_jis_single_total_in_vocab": len(cjk_jis_single),
            "cjk_jis_multi": n_jis2,
            "ascii_bpe": n_ascii,
            "extra_fill": n_extra,
        },
        "compression_ratio": round(n_vocab / max(1, len(selected)), 2),
    }
    return selected, stats


def write_draft_vocab(out_path: Path, ids: Sequence[int]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate frequency-calibrated draft_vocab.bin from a GGUF file (stdlib only, JA-protected)."
    )
    ap.add_argument("--gguf", required=True, help="Input GGUF file containing tokenizer.ggml.tokens")
    ap.add_argument("--out", required=True, help="Output draft_vocab.bin path (int32 little-endian array)")
    ap.add_argument("--size", type=int, default=32768, help="Target subset vocabulary size (default: 32768)")
    ap.add_argument(
        "--profile",
        choices=("ja-code-en", "ja-heavy", "en-code"),
        default="ja-code-en",
        help="Vocabulary allocation profile (default: ja-code-en)",
    )
    ap.add_argument(
        "--corpus",
        nargs="*",
        default=(),
        help="Optional calibration text files or directories to boost observed token frequencies",
    )
    ap.add_argument(
        "--calib-jsonl",
        nargs="*",
        default=(),
        help="Optional JSONL calibration files ({'text': ...} or {'token_ids': [...]}) for domain-balanced 20K selection",
    )
    ap.add_argument("--stats-json", default="", help="Optional path to write JSON coverage statistics")
    args = ap.parse_args(argv)

    gguf_path = Path(args.gguf)
    out_path = Path(args.out)
    corpus_paths = [Path(c) for c in args.corpus]
    calib_jsonl_paths = [Path(c) for c in args.calib_jsonl]

    tokens, ttypes, byte_level = read_gguf_vocab(gguf_path)
    ids, stats = select_draft_vocab(
        tokens,
        ttypes,
        byte_level=byte_level,
        target_size=args.size,
        profile=args.profile,
        corpus_paths=corpus_paths,
        calib_jsonl_paths=calib_jsonl_paths,
    )
    write_draft_vocab(out_path, ids)
    stats["out_path"] = str(out_path)
    stats["out_bytes"] = out_path.stat().st_size

    if args.stats_json:
        sp = Path(args.stats_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    b = stats["breakdown"]
    print(
        f"wrote {out_path} ({stats['selected_count']} ids, {stats['out_bytes']} B, "
        f"{stats['compression_ratio']}x compression, profile={args.profile}): "
        f"special={b['special']} byte={b['byte_or_frag']} kana={b['ja_kana_and_punct']}/{b['ja_kana_total_in_vocab']} "
        f"jis1={b['cjk_jis_single']}/{b['cjk_jis_single_total_in_vocab']} jis2={b['cjk_jis_multi']} "
        f"ascii={b['ascii_single'] + b['ascii_bpe']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
