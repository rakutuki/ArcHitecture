# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Self-contained GPT-2 byte-level BPE tokenizer loaded from a pack/tokenizer directory.

Files (all in one directory): vocab.json (dict token->id or list), merges.txt, and optionally token_type.json and
tokenizer.json (special_ids, pre_pattern, add_bos_token, ignore_merges). Standard library only; if the third-party
`regex` module happens to be installed it is used for the exact Unicode pre-tokenizer pattern, otherwise an
approximation based on the standard `re` module is used.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

try:  # optional
    import regex as _regex
except ImportError:  # pragma: no cover - depends on environment
    _regex = None

_CONTROL, _USER_DEFINED = 3, 4
_NAMED_SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                   "<think>", "</think>", "<tool_call>", "</tool_call>", "<|return|>", "<|call|>"]
_EOS_TEXTS = ["<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>"]
_EOS_KEYS = ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id")

# Approximation of the Qwen pre-tokenizer pattern using only `re` (\p{L} ~ [^\W\d_], \p{N} ~ \d).
_APPROX_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
                   r"|(?:[^\r\n\w]|_)?[^\W\d_]+"
                   r"|\d"
                   r"| ?(?:[^\s\w]|_)+[\r\n]*"
                   r"|\s*[\r\n]+"
                   r"|\s+(?!\S)"
                   r"|\s+")


def _bytes_to_unicode():
    """Standard GPT-2 reversible byte -> printable unicode char table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


class BpeTokenizer:
    is_fallback = False

    def __init__(self, vocab, merges, token_types=None, meta=None):
        meta = meta or {}
        self.vocab = dict(vocab)  # token str -> id
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.ranks = {pair: r for r, pair in enumerate(merges)}
        self.token_types = token_types or {}
        self.add_bos_token = bool(meta.get("add_bos_token", False))
        self.ignore_merges = bool(meta.get("ignore_merges", False))

        # special tokens recognised in text
        spec = set()
        for tid, ty in self.token_types.items():
            if ty in (_CONTROL, _USER_DEFINED) and tid in self.id_to_token:
                spec.add(self.id_to_token[tid])
        spec.update(t for t in _NAMED_SPECIALS if t in self.vocab)
        self._special_tokens = spec
        self.special_ids = {t: self.vocab[t] for t in sorted(spec)}
        meta_ids = meta.get("special_ids") or {}
        ids_meta = {}
        if isinstance(meta_ids, dict):
            for k, v in meta_ids.items():
                try:
                    ids_meta[str(k)] = int(v)
                except (TypeError, ValueError):
                    continue
        self.special_ids.update(ids_meta)
        self._bos_id = ids_meta.get("tokenizer.ggml.bos_token_id")

        eos = {v for k, v in ids_meta.items() if k in _EOS_KEYS}
        eos.update(self.vocab[t] for t in _EOS_TEXTS if t in self.vocab)
        self.eos_ids = sorted(eos)

        self._special_re = None
        if spec:
            alts = sorted(spec, key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in alts) + ")")

        self._pre = self._compile_pre(meta.get("pre_pattern"))
        self._bpe = lru_cache(maxsize=65536)(self._bpe_uncached)

    # ---- loading -------------------------------------------------------------------------------------------
    @classmethod
    def from_dir(cls, path):
        d = Path(path)
        raw = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        if isinstance(raw, list):
            vocab = {t: i for i, t in enumerate(raw)}
        elif isinstance(raw, dict):
            vocab = {str(t): int(i) for t, i in raw.items()}
        else:
            raise ValueError("vocab.json must be a dict or a list")
        merges = []
        for line in (d / "merges.txt").read_text(encoding="utf-8").split("\n"):
            line = line.rstrip("\r")
            if not line or line.startswith("#version"):
                continue
            parts = line.split(" ")
            if len(parts) == 2 and parts[0] and parts[1]:
                merges.append((parts[0], parts[1]))
        types = {}
        tt = d / "token_type.json"
        if tt.exists():
            t = json.loads(tt.read_text(encoding="utf-8"))
            if isinstance(t, list):
                types = {i: int(v) for i, v in enumerate(t)}
            elif isinstance(t, dict):
                for k, v in t.items():
                    if str(k).lstrip("-").isdigit():
                        types[int(k)] = int(v)
                    elif k in vocab:
                        types[vocab[k]] = int(v)
        meta = {}
        tj = d / "tokenizer.json"
        if tj.exists():
            m = json.loads(tj.read_text(encoding="utf-8"))
            if isinstance(m, dict):
                meta = m
        return cls(vocab, merges, types, meta)

    def _compile_pre(self, pattern):
        if _regex is not None and isinstance(pattern, str) and pattern:
            try:
                return _regex.compile(pattern)
            except Exception:
                pass
        return re.compile(_APPROX_PATTERN)

    # ---- BPE -----------------------------------------------------------------------------------------------
    def _bpe_uncached(self, word):
        """word: string of byte-level unicode chars -> tuple of token ids."""
        if self.ignore_merges and word in self.vocab:
            return (self.vocab[word],)
        parts = list(word)
        ranks = self.ranks
        while len(parts) > 1:
            best, best_i = None, -1
            for i in range(len(parts) - 1):
                r = ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        out = []
        for p in parts:
            if p in self.vocab:
                out.append(self.vocab[p])
            else:  # unknown merged piece: fall back to single byte chars that exist
                out.extend(self.vocab[c] for c in p if c in self.vocab)
        return tuple(out)

    def _encode_plain(self, text):
        out = []
        for m in self._pre.finditer(text):
            piece = m.group(0)
            if not piece:
                continue
            word = "".join(_B2U[b] for b in piece.encode("utf-8"))
            out.extend(self._bpe(word))
        return out

    # ---- public API ----------------------------------------------------------------------------------------
    def encode(self, text, parse_special=True):
        out = []
        if self.add_bos_token and self._bos_id is not None:
            out.append(self._bos_id)
        if parse_special and self._special_re is not None:
            for part in self._special_re.split(text):
                if not part:
                    continue
                if part in self._special_tokens:
                    out.append(self.vocab[part])
                else:
                    out.extend(self._encode_plain(part))
        else:
            out.extend(self._encode_plain(text))
        return out

    def encode_plain_spans(self, text, plain_spans):
        """Encode `text` with special-token parsing, treating matches inside `plain_spans` as ordinary text."""
        if not plain_spans:
            return self.encode(text, parse_special=True)
        out = []
        if self.add_bos_token and self._bos_id is not None:
            out.append(self._bos_id)
        if self._special_re is None:
            out.extend(self._encode_plain(text))
            return out
        pos = 0
        for m in self._special_re.finditer(text):
            s, e = m.start(), m.end()
            if any(ps <= s and e <= pe for ps, pe in plain_spans):
                continue
            if s > pos:
                out.extend(self._encode_plain(text[pos:s]))
            out.append(self.vocab[m.group(0)])
            pos = e
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def token_to_bytes(self, tid):
        """Return raw UTF-8 bytes of a single non-special token ID (empty bytes if unknown/special)."""
        tok = self.id_to_token.get(int(tid))
        if tok is None or tok in self._special_tokens:
            return b""
        buf = bytearray()
        for c in tok:
            b = _U2B.get(c)
            if b is not None:
                buf.append(b)
            else:
                buf.extend(c.encode("utf-8"))
        return bytes(buf)

    def decode(self, ids):
        out, buf = [], bytearray()
        for i in ids:
            tok = self.id_to_token.get(int(i))
            if tok is None:
                continue
            if tok in self._special_tokens:
                out.append(bytes(buf).decode("utf-8", "replace"))
                buf = bytearray()
                out.append(tok)
            else:
                for c in tok:
                    b = _U2B.get(c)
                    if b is not None:
                        buf.append(b)
                    else:
                        buf.extend(c.encode("utf-8"))
        out.append(bytes(buf).decode("utf-8", "replace"))
        return "".join(out)
