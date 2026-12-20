# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Muse Glimmer 1.5 (202,048 vocab, pre=inkling2 / GPT-4o, ignore_merges=True) pure-stdlib BPE tokenizer.

Supports:
  - Direct zero-dependency loading from a Muse Glimmer 1.5 GGUF file (only reads header KV).
  - Exact GPT-4o / o200k pre-tokenization (uses third-party `regex` if available, or an exact
    pure-stdlib `unicodedata` class-regex equivalent with zero external dependencies).
  - `ignore_merges = True` semantics matching llama.cpp `LLAMA_VOCAB_PRE_TYPE_GPT4O` + `inkling2`:
    whole pre-tokenized pieces that exist directly in the vocabulary map straight to their ID.
  - Full 2,048 control token recognition (IDs 200000..202047) with atomic longest-match splitting.
  - Streaming incremental UTF-8 decoder safe across multi-byte Japanese/emoji token boundaries.
"""
from __future__ import annotations

import codecs
import json
import re
import struct
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:  # optional acceleration when installed
    import regex as _regex  # type: ignore
except ImportError:  # pragma: no cover
    _regex = None

# Canonical Muse Glimmer 1.5 special token IDs (verified from Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf)
MG_TOKEN_BOS = 200000            # <|begin_of_text|>
MG_TOKEN_EOS = 200001            # <|end_of_text|>
MG_TOKEN_EOM = 200007            # <|eom|>
MG_TOKEN_EOT = 200008            # <|eot|>
MG_TOKEN_PAD = 200018            # <|finetune_right_pad|>
MG_TOKEN_START = 200022          # <|start|>
MG_TOKEN_MESSAGE = 200023        # <|message|>
MG_TOKEN_IMAGE_START = 200080    # <|image_start|>
MG_TOKEN_IMAGE_END = 200081      # <|image_end|>
MG_TOKEN_VID_START = 200082      # <|vid_start|>
MG_TOKEN_VID_END = 200083        # <|vid_end|>
MG_TOKEN_VID_FRAME_SEP = 200087  # <|vid_frame_separator|>
MG_TOKEN_IMAGE = 200090          # <|image|>
MG_TOKEN_VIDEO = 200091          # <|video|>
MG_TOKEN_PATCH = 200092          # <|patch|>

MG_SPECIAL_TOKENS: Dict[str, int] = {
    "<|begin_of_text|>": MG_TOKEN_BOS,
    "<|end_of_text|>": MG_TOKEN_EOS,
    "<|eom|>": MG_TOKEN_EOM,
    "<|eot|>": MG_TOKEN_EOT,
    "<|finetune_right_pad|>": MG_TOKEN_PAD,
    "<|start|>": MG_TOKEN_START,
    "<|message|>": MG_TOKEN_MESSAGE,
    "<|image_start|>": MG_TOKEN_IMAGE_START,
    "<|image_end|>": MG_TOKEN_IMAGE_END,
    "<|vid_start|>": MG_TOKEN_VID_START,
    "<|vid_end|>": MG_TOKEN_VID_END,
    "<|vid_frame_separator|>": MG_TOKEN_VID_FRAME_SEP,
    "<|image|>": MG_TOKEN_IMAGE,
    "<|video|>": MG_TOKEN_VIDEO,
    "<|patch|>": MG_TOKEN_PATCH,
}

# GPT-4o / o200k_base pre-tokenizer regex (used by llama.cpp tokenizer.ggml.pre == "inkling2")
GPT4O_PRE_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_GPT4O_REGEX_COMPILED = _regex.compile(GPT4O_PRE_PATTERN) if _regex is not None else None
_NON_WS_CTRL = frozenset("\x1c\x1d\x1e\x1f")

# Pure-stdlib exact GPT-4o class mapper:
#   U = Lu/Lt, l = Ll, o = Lm/Lo, m = M, N = \p{N},
#   ' ' / '/' / '\r' / '\n' literal, t = other \s, P = all other punctuation/symbol/control.
# Contractions ('s, 't, 're, 've, 'm, 'll, 'd) are handled by matching the class string
# and extending over an immediately following English apostrophe suffix on the raw text.
_STDLIB_CLASS_RE = re.compile(
    r"[ m/Pt]?[Uom]*[lom]+"
    r"|[ m/Pt]?[Uom]+[lom]*"
    r"|N{1,3}"
    r"| ?[mP/]+[\r\n/]*"
    r"|[ t\r\n]*[\r\n]+"
    r"|[ t\r\n]+(?![^ t\r\n])"
    r"|[ t\r\n]+"
)
_CONTRACTION_RE = re.compile(r"'(?:s|t|re|ve|m|ll|d)", re.IGNORECASE)


def _gpt4o_char_class(ch: str) -> str:
    if ch in "\r\n /":
        return ch
    if ch.isspace() and ch not in _NON_WS_CTRL:
        return "t"
    cat = unicodedata.category(ch)
    if cat in ("Lu", "Lt"):
        return "U"
    if cat == "Ll":
        return "l"
    if cat in ("Lm", "Lo"):
        return "o"
    if cat[0] == "M":
        return "m"
    if cat[0] == "N":
        return "N"
    return "P"


def gpt4o_pretokenize(text: str) -> List[str]:
    """Split text using the exact GPT-4o / inkling2 pre-tokenizer regex."""
    if not text:
        return []
    if _GPT4O_REGEX_COMPILED is not None:
        return _GPT4O_REGEX_COMPILED.findall(text)

    cls = "".join(_gpt4o_char_class(c) for c in text)
    out: List[str] = []
    n = len(text)
    pos = 0
    while pos < n:
        m = _STDLIB_CLASS_RE.match(cls, pos)
        if m is None or m.end() <= pos:
            out.append(text[pos : pos + 1])
            pos += 1
            continue
        end = m.end()
        # Check if this matched a word branch (ends with letter/mark class) and is followed by contraction
        last_c = cls[end - 1]
        if last_c in ("U", "l", "o", "m") and end < n and text[end] == "'":
            cm = _CONTRACTION_RE.match(text, end)
            if cm is not None:
                end = cm.end()
        out.append(text[pos:end])
        pos = end
    return out


def _build_gpt2_byte_tables() -> Tuple[Dict[int, str], Dict[str, int]]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {v: k for k, v in b2u.items()}
    return b2u, u2b


_BYTE_TO_UNICODE, _UNICODE_TO_BYTE = _build_gpt2_byte_tables()

# GGUF scalar sizes for skipping metadata fields
_GGUF_SCALAR_BYTES = {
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


class MgStreamDecoder:
    """Incremental UTF-8 byte decoder for token-by-token streaming without splitting multi-byte glyphs."""

    def __init__(self, tokenizer: "MgBpeTokenizer", skip_special: bool = False) -> None:
        self._tok = tokenizer
        self._skip_special = skip_special
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def push(self, token_id: int) -> str:
        if self._tok.is_special(token_id):
            flushed = self._decoder.decode(b"", final=False)
            if self._skip_special:
                return flushed
            return flushed + self._tok.id_to_token(token_id)
        raw = self._tok.token_bytes(token_id)
        return self._decoder.decode(raw, final=False)

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)


class MgBpeTokenizer:
    """Pure-stdlib GPT-2 Byte-BPE tokenizer configured for Muse Glimmer 1.5 (inkling2)."""

    def __init__(
        self,
        tokens: Sequence[str],
        merges: Sequence[str] = (),
        token_types: Optional[Sequence[int]] = None,
        *,
        bos_token_id: int = MG_TOKEN_BOS,
        eos_token_id: int = MG_TOKEN_EOS,
        eot_token_id: int = MG_TOKEN_EOT,
        eom_token_id: int = MG_TOKEN_EOM,
        pad_token_id: int = MG_TOKEN_PAD,
        add_bos_token: bool = True,
        ignore_merges: bool = True,
        pre_type: str = "inkling2",
        chat_template: str = "",
    ) -> None:
        self.id_to_str: List[str] = list(tokens)
        self.vocab_size: int = len(self.id_to_str)
        self.str_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_str)}
        self.token_types: List[int] = list(token_types) if token_types is not None else [1] * self.vocab_size

        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.eot_token_id = eot_token_id
        self.eom_token_id = eom_token_id
        self.pad_token_id = pad_token_id
        self.add_bos_token = bool(add_bos_token)
        self.ignore_merges = bool(ignore_merges)
        self.pre_type = pre_type
        self.chat_template = chat_template

        # Special / control tokens (token_type == 3 or 4, plus canonical MG_SPECIAL_TOKENS present in vocab)
        self.special_str_to_id: Dict[str, int] = {}
        self.special_ids: set[int] = set()
        for tid, (tok, ttype) in enumerate(zip(self.id_to_str, self.token_types)):
            if ttype in (3, 4) or (tok.startswith("<|") and tok.endswith("|>") and tid >= 200000):
                if tok:
                    self.special_str_to_id[tok] = tid
                    self.special_ids.add(tid)
        for name in MG_SPECIAL_TOKENS:
            tid = self.str_to_id.get(name)
            if tid is not None:
                self.special_str_to_id[name] = tid
                self.special_ids.add(tid)

        # Build regex for atomic longest-match splitting on non-reserved active specials + any <|...|> token
        if self.special_str_to_id:
            # Prefer fast literal pattern matching any `<|...|>` candidate and looking up in special_str_to_id
            non_pipe = [s for s in self.special_str_to_id if not (s.startswith("<|") and s.endswith("|>"))]
            parts = [r"<\|[^|\r\n]{1,80}\|>"]
            if non_pipe:
                non_pipe.sort(key=len, reverse=True)
                parts.extend(re.escape(s) for s in non_pipe)
            self._special_re: Optional[re.Pattern[str]] = re.compile("|".join(parts))
        else:
            self._special_re = None

        # Merge rank table
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, line in enumerate(merges):
            sp = line.split(" ")
            if len(sp) == 2:
                self.bpe_ranks[(sp[0], sp[1])] = rank

        # Precompute byte representation for fast decoding
        self._token_bytes_cache: Dict[int, bytes] = {}

        # Per-instance LRU cache for BPE piece encoding
        @lru_cache(maxsize=65536)
        def _bpe_encode_cached(word: str) -> Tuple[int, ...]:
            return self._bpe_encode_piece_uncached(word)

        self._bpe_encode_piece = _bpe_encode_cached

    @classmethod
    def from_gguf(cls, gguf_path: str | Path) -> "MgBpeTokenizer":
        """Load tokenizer directly from a Muse Glimmer GGUF file (reads KV header only)."""
        path = Path(gguf_path)
        tokens: Optional[List[str]] = None
        merges: List[str] = []
        token_types: Optional[List[int]] = None
        meta: Dict[str, object] = {}

        with path.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {path}")
            ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if ver not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {ver}: {path}")

            def read_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")

            def skip_val(vtype: int) -> None:
                if vtype == 8:
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
                elif vtype == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(cnt):
                            n = struct.unpack("<Q", f.read(8))[0]
                            f.seek(n, 1)
                    elif et in _GGUF_SCALAR_BYTES:
                        f.seek(_GGUF_SCALAR_BYTES[et] * cnt, 1)
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                elif vtype in _GGUF_SCALAR_BYTES:
                    f.seek(_GGUF_SCALAR_BYTES[vtype], 1)
                else:
                    raise ValueError(f"Unknown GGUF value type {vtype}")

            def read_scalar(vtype: int) -> object:
                if vtype == 8:
                    return read_str()
                if vtype == 4:
                    return struct.unpack("<I", f.read(4))[0]
                if vtype == 5:
                    return struct.unpack("<i", f.read(4))[0]
                if vtype == 6:
                    return struct.unpack("<f", f.read(4))[0]
                if vtype == 7:
                    return bool(f.read(1)[0])
                if vtype == 10:
                    return struct.unpack("<Q", f.read(8))[0]
                if vtype == 11:
                    return struct.unpack("<q", f.read(8))[0]
                skip_val(vtype)
                return None

            wanted_scalars = {
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.eot_token_id",
                "tokenizer.ggml.eom_token_id",
                "tokenizer.ggml.padding_token_id",
                "tokenizer.ggml.add_bos_token",
                "tokenizer.ggml.pre",
                "tokenizer.chat_template",
            }

            for _ in range(n_kv):
                key = read_str()
                vtype = struct.unpack("<I", f.read(4))[0]
                if key == "tokenizer.ggml.tokens" and vtype == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et != 8:
                        raise ValueError("tokenizer.ggml.tokens is not string array")
                    tokens = [read_str() for _ in range(cnt)]
                elif key == "tokenizer.ggml.merges" and vtype == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et != 8:
                        raise ValueError("tokenizer.ggml.merges is not string array")
                    merges = [read_str() for _ in range(cnt)]
                elif key == "tokenizer.ggml.token_type" and vtype == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 5:
                        token_types = list(struct.unpack(f"<{cnt}i", f.read(4 * cnt)))
                    elif et == 4:
                        token_types = list(struct.unpack(f"<{cnt}I", f.read(4 * cnt)))
                    else:
                        skip_val(9)
                elif key in wanted_scalars:
                    meta[key] = read_scalar(vtype)
                else:
                    skip_val(vtype)

        if tokens is None:
            raise ValueError(f"GGUF file missing tokenizer.ggml.tokens: {path}")

        pre = str(meta.get("tokenizer.ggml.pre") or "inkling2")
        ignore_merges = pre == "inkling2"
        bos_id = int(meta.get("tokenizer.ggml.bos_token_id", MG_TOKEN_BOS))
        eos_id = int(meta.get("tokenizer.ggml.eos_token_id", MG_TOKEN_EOS))
        eot_id = int(meta.get("tokenizer.ggml.eot_token_id", MG_TOKEN_EOT))
        eom_id = int(meta.get("tokenizer.ggml.eom_token_id", MG_TOKEN_EOM))
        pad_id = int(meta.get("tokenizer.ggml.padding_token_id", MG_TOKEN_PAD))
        add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", True))
        chat_tpl = str(meta.get("tokenizer.chat_template") or "")

        return cls(
            tokens=tokens,
            merges=merges,
            token_types=token_types,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            eot_token_id=eot_id,
            eom_token_id=eom_id,
            pad_token_id=pad_id,
            add_bos_token=add_bos,
            ignore_merges=ignore_merges,
            pre_type=pre,
            chat_template=chat_tpl,
        )

    def save_cache(self, cache_dir: str | Path) -> Path:
        """Export lightweight JSON tokenizer cache (no weights) for instant startup."""
        out = Path(cache_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "vocab.json").write_text(json.dumps(self.id_to_str, ensure_ascii=False), encoding="utf-8")
        (out / "merges.txt").write_text(
            "\n".join(f"{a} {b}" for (a, b), _ in sorted(self.bpe_ranks.items(), key=lambda kv: kv[1])),
            encoding="utf-8",
        )
        meta = {
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "eot_token_id": self.eot_token_id,
            "eom_token_id": self.eom_token_id,
            "pad_token_id": self.pad_token_id,
            "add_bos_token": self.add_bos_token,
            "ignore_merges": self.ignore_merges,
            "pre_type": self.pre_type,
            "special_ids": sorted(self.special_ids),
            "chat_template": self.chat_template,
        }
        (out / "mg_tokenizer_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_cache(cls, cache_dir: str | Path) -> "MgBpeTokenizer":
        d = Path(cache_dir)
        tokens = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        merges_path = d / "merges.txt"
        merges = [ln for ln in merges_path.read_text(encoding="utf-8").splitlines() if ln] if merges_path.exists() else []
        meta = json.loads((d / "mg_tokenizer_meta.json").read_text(encoding="utf-8"))
        ttypes = [1] * len(tokens)
        for sid in meta.get("special_ids", []):
            if 0 <= sid < len(ttypes):
                ttypes[sid] = 3
        return cls(
            tokens=tokens,
            merges=merges,
            token_types=ttypes,
            bos_token_id=int(meta.get("bos_token_id", MG_TOKEN_BOS)),
            eos_token_id=int(meta.get("eos_token_id", MG_TOKEN_EOS)),
            eot_token_id=int(meta.get("eot_token_id", MG_TOKEN_EOT)),
            eom_token_id=int(meta.get("eom_token_id", MG_TOKEN_EOM)),
            pad_token_id=int(meta.get("pad_token_id", MG_TOKEN_PAD)),
            add_bos_token=bool(meta.get("add_bos_token", True)),
            ignore_merges=bool(meta.get("ignore_merges", True)),
            pre_type=str(meta.get("pre_type", "inkling2")),
            chat_template=str(meta.get("chat_template", "")),
        )

    def is_special(self, token_id: int) -> bool:
        return token_id in self.special_ids

    def id_to_token(self, token_id: int) -> str:
        if 0 <= token_id < self.vocab_size:
            return self.id_to_str[token_id]
        return ""

    def token_to_id(self, token: str) -> Optional[int]:
        return self.str_to_id.get(token)

    def token_bytes(self, token_id: int) -> bytes:
        cached = self._token_bytes_cache.get(token_id)
        if cached is not None:
            return cached
        tok = self.id_to_token(token_id)
        if token_id in self.special_ids:
            raw = tok.encode("utf-8")
        else:
            out = bytearray()
            for ch in tok:
                b = _UNICODE_TO_BYTE.get(ch)
                if b is not None:
                    out.append(b)
                else:
                    out.extend(ch.encode("utf-8"))
            raw = bytes(out)
        self._token_bytes_cache[token_id] = raw
        return raw

    def _bpe_encode_piece_uncached(self, piece: str) -> Tuple[int, ...]:
        raw = piece.encode("utf-8")
        mapped = "".join(_BYTE_TO_UNICODE[b] for b in raw)

        # llama.cpp `inkling2` sets `ignore_merges = true`: direct vocab match wins before running merges.
        if self.ignore_merges:
            direct = self.str_to_id.get(mapped)
            if direct is not None and direct not in self.special_ids:
                return (direct,)

        if len(mapped) == 1:
            tid = self.str_to_id.get(mapped)
            return (tid,) if tid is not None else ()

        symbols: List[str] = list(mapped)
        ranks = self.bpe_ranks
        if ranks:
            while len(symbols) > 1:
                best_rank: Optional[int] = None
                best_pair: Optional[Tuple[str, str]] = None
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i + 1])
                    r = ranks.get(pair)
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_pair = pair
                if best_pair is None:
                    break
                a, b = best_pair
                merged = a + b
                new_syms: List[str] = []
                i = 0
                n = len(symbols)
                while i < n:
                    if i + 1 < n and symbols[i] == a and symbols[i + 1] == b:
                        new_syms.append(merged)
                        i += 2
                    else:
                        new_syms.append(symbols[i])
                        i += 1
                symbols = new_syms
        else:
            # Greedy longest-match fallback when merges are empty (synthetic tests)
            out_ids: List[int] = []
            i = 0
            n = len(mapped)
            while i < n:
                matched = False
                for j in range(min(n, i + 32), i, -1):
                    tid = self.str_to_id.get(mapped[i:j])
                    if tid is not None and tid not in self.special_ids:
                        out_ids.append(tid)
                        i = j
                        matched = True
                        break
                if not matched:
                    i += 1
            return tuple(out_ids)

        res: List[int] = []
        for sym in symbols:
            tid = self.str_to_id.get(sym)
            if tid is not None:
                res.append(tid)
            else:
                for ch in sym:
                    cid = self.str_to_id.get(ch)
                    if cid is not None:
                        res.append(cid)
        return tuple(res)

    def encode(self, text: str, *, add_bos: bool = False, parse_special: bool = True) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_token_id)
        if not text:
            return ids

        if not parse_special or self._special_re is None:
            for piece in gpt4o_pretokenize(text):
                ids.extend(self._bpe_encode_piece(piece))
            return ids

        pos = 0
        n = len(text)
        for m in self._special_re.finditer(text):
            tok_str = m.group(0)
            sid = self.special_str_to_id.get(tok_str)
            if sid is None:
                continue
            if m.start() > pos:
                for piece in gpt4o_pretokenize(text[pos : m.start()]):
                    ids.extend(self._bpe_encode_piece(piece))
            ids.append(sid)
            pos = m.end()
        if pos < n:
            for piece in gpt4o_pretokenize(text[pos:]):
                ids.extend(self._bpe_encode_piece(piece))
        return ids

    def decode(self, token_ids: Iterable[int], *, skip_special: bool = False) -> str:
        dec = MgStreamDecoder(self, skip_special=skip_special)
        parts = [dec.push(int(tid)) for tid in token_ids]
        parts.append(dec.flush())
        return "".join(parts)

    def stream_decoder(self, *, skip_special: bool = False) -> MgStreamDecoder:
        return MgStreamDecoder(self, skip_special=skip_special)
