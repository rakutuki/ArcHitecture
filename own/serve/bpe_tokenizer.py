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
import unicodedata
from functools import lru_cache
from pathlib import Path

try:  # optional
    import regex as _regex
except ImportError:  # pragma: no cover - depends on environment
    _regex = None

_CONTROL, _USER_DEFINED = 3, 4
_NAMED_SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                   "<think>", "</think>", "<tool_call>", "</tool_call>", "<|return|>", "<|call|>",
                   "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>",
                   "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<|EOT|>",
                   "｜DSML｜", "<dsml:", "</dsml:",
                   "<｜begin▁sys｜>", "<｜end▁sys｜>", "<｜latest_reminder｜>",
                   "<｜deepseek_image｜>"]
_EOS_TEXTS = ["<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>", "<｜end▁of▁sentence｜>", "<|EOT|>"]
_EOS_KEYS = ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id")

# DeepSeek-V3 / DeepSeek-V4.1 (`joyai-llm`) 3-stage pre-tokenizer regexes (llama.cpp LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM).
_JOYAI_PRE_NAMES = frozenset({"joyai-llm", "deepseek-v3", "deepseek3", "deepseek-llm", "hunyuan-dense"})
_JOYAI_STAGE1_RE = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9\uFF10-\uFF19]{1,3}")
_JOYAI_STAGE2_RE = re.compile(r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+")
_JOYAI_REGEX_EXPRS = (
    r"\p{N}{1,3}",
    r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
)
_ASCII_PUNCT_SET = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")

# Mistral Tekken (tiktoken-derived; gguf `tokenizer.ggml.pre == "tekken"` or `"tekken-num3"`).
_TEKKEN_PRE_NAMES = frozenset({"tekken", "tekken-num3"})
TEKKEN_PRE_PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                      r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                      r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
TEKKEN_NUM3_PRE_PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                           r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                           r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# Tekken control tokens recognised as specials only when pre == tekken (never for other vocabularies).
_TEKKEN_NAMED_SPECIALS = ["<s>", "</s>", "<unk>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
                          "[CALL_ID]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
                          "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
                          "[IMG]", "[IMG_BREAK]", "[IMG_END]"]
_TEKKEN_EOS_TEXTS = ["</s>"]
_NON_WS_CTRL = frozenset("\x1c\x1d\x1e\x1f")  # str.isspace() True but not Unicode White_Space


def _tekken_class(ch):
    """Map one char to a 1-char class so the Tekken \\p{..} pattern can be evaluated with the stdlib `re`."""
    if ch in "\r\n ":
        return ch
    if ch == "/":
        return "/"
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


# Same alternation order/semantics as TEKKEN_PRE_PATTERN, over the class string
# (U=Lu/Lt, l=Ll, o=Lm/Lo, m=M, N=\p{N}, t=other \s, P=everything else, ' ' '/' CR LF literal).
_TEKKEN_CLASS_RE = re.compile("[ m/Pt]?[Uom]*[lom]+|[ m/Pt]?[Uom]+[lom]*|N| ?[mP/]+[\r\n/]*"
                              "|[ t\r\n]*[\r\n]+|[ t\r\n]+(?![^ t\r\n])|[ t\r\n]+")
_TEKKEN_NUM3_CLASS_RE = re.compile("[ m/Pt]?[Uom]*[lom]+|[ m/Pt]?[Uom]+[lom]*|N{1,3}| ?[mP/]+[\r\n/]*"
                                   "|[ t\r\n]*[\r\n]+|[ t\r\n]+(?![^ t\r\n])|[ t\r\n]+")


def tekken_pretokenize(text, num3=False):
    """Stdlib-exact Tekken pre-tokenizer (used when the third-party `regex` module is unavailable)."""
    if not text:
        return []
    cls = "".join(_tekken_class(c) for c in text)
    rx = _TEKKEN_NUM3_CLASS_RE if num3 else _TEKKEN_CLASS_RE
    return [text[m.start():m.end()] for m in rx.finditer(cls) if m.end() > m.start()]


def _split_regex_stage(pieces, pat):
    """Apply one llama.cpp-style pre-tokenizer stage: matched spans stay atomic, unmatched gaps pass forward."""
    out = []
    for piece, done in pieces:
        if done or not piece:
            if piece:
                out.append((piece, done))
            continue
        pos = 0
        for m in pat.finditer(piece):
            s, e = m.start(), m.end()
            if s > pos:
                out.append((piece[pos:s], False))
            if e > s:
                out.append((piece[s:e], True))
            pos = e
        if pos < len(piece):
            out.append((piece[pos:], False))
    return out


def _joyai_stage3_stdlib(text):
    """Exact pure-stdlib implementation of joyai-llm stage 3 regex using unicodedata categories (L, M, P, S)."""
    out = []
    n = len(text)
    i = 0
    cat_of = unicodedata.category
    while i < n:
        ch = text[i]
        # Branch 1: [ASCII_PUNCT][A-Za-z]+
        if ch in _ASCII_PUNCT_SET and i + 1 < n and text[i + 1].isascii() and text[i + 1].isalpha():
            j = i + 2
            while j < n and text[j].isascii() and text[j].isalpha():
                j += 1
            out.append(text[i:j])
            i = j
            continue
        c0 = cat_of(ch)[0]
        # Branch 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        if c0 in ("L", "M"):
            j = i + 1
            while j < n and cat_of(text[j])[0] in ("L", "M"):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if ch not in ("\r", "\n") and c0 not in ("L", "P", "S") and i + 1 < n and cat_of(text[i + 1])[0] in ("L", "M"):
            j = i + 2
            while j < n and cat_of(text[j])[0] in ("L", "M"):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # Branch 3: " "?[\p{P}\p{S}]+[\r\n]*
        if c0 in ("P", "S") or (ch == " " and i + 1 < n and cat_of(text[i + 1])[0] in ("P", "S")):
            j = i + (1 if ch == " " else 0)
            while j < n and cat_of(text[j])[0] in ("P", "S"):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # Branches 4/5/6: \s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.isspace():
            j = i
            while j < n and text[j].isspace():
                j += 1
            # Check if whitespace run contains \r or \n -> Branch 4: \s*[\r\n]+ (up to last \r/\n in run)
            last_nl = -1
            for k in range(i, j):
                if text[k] in ("\r", "\n"):
                    last_nl = k
            if last_nl >= i:
                out.append(text[i:last_nl + 1])
                i = last_nl + 1
                continue
            # Branch 5: \s+(?!\S) -> if followed by non-space and run length > 1, leave last space for next token
            if j < n and j - i > 1:
                out.append(text[i:j - 1])
                i = j - 1
                continue
            # Branch 6: \s+
            out.append(text[i:j])
            i = j
            continue
        # Fallback: single unmatched char
        out.append(ch)
        i += 1
    return out


def joyai_llm_pretokenize(text):
    """Split text using the exact 3-stage joyai-llm / deepseek-v3 pre-tokenizer (stdlib-only safe)."""
    if not text:
        return []
    if _regex is not None:
        pieces = [(text, False)]
        for expr in _JOYAI_REGEX_EXPRS:
            pieces = _split_regex_stage(pieces, _regex.compile(expr))
        return [p for p, _ in pieces if p]
    # Pure-stdlib exact 3-stage pipeline:
    # Stage 1: \p{N}{1,3}
    s1 = []
    n = len(text)
    i = 0
    while i < n:
        if unicodedata.category(text[i])[0] == "N":
            j = i + 1
            while j < n and j - i < 3 and unicodedata.category(text[j])[0] == "N":
                j += 1
            s1.append((text[i:j], True))
            i = j
        else:
            j = i + 1
            while j < n and unicodedata.category(text[j])[0] != "N":
                j += 1
            s1.append((text[i:j], False))
            i = j
    # Stage 2: [一-龥぀-ゟ゠-ヿ]+
    s2 = _split_regex_stage(s1, _JOYAI_STAGE2_RE)
    # Stage 3: remaining unmatched gaps
    out = []
    for piece, done in s2:
        if not piece:
            continue
        if done:
            out.append(piece)
        else:
            out.extend(_joyai_stage3_stdlib(piece))
    return out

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
        self.pre_name = str(meta.get("pre") or "").lower()
        self._use_tekken_pre = self.pre_name in _TEKKEN_PRE_NAMES
        # tekken (tiktoken-style) vocabularies ignore merges for whole-word hits unless told otherwise
        self.ignore_merges = bool(meta.get("ignore_merges", self._use_tekken_pre))

        # special tokens recognised in text
        spec = set()
        for tid, ty in self.token_types.items():
            if ty in (_CONTROL, _USER_DEFINED) and tid in self.id_to_token:
                spec.add(self.id_to_token[tid])
        spec.update(t for t in _NAMED_SPECIALS if t in self.vocab)
        if self._use_tekken_pre:
            spec.update(t for t in _TEKKEN_NAMED_SPECIALS if t in self.vocab)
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
        if self._use_tekken_pre:
            eos.update(self.vocab[t] for t in _TEKKEN_EOS_TEXTS if t in self.vocab)
        self.eos_ids = sorted(eos)

        self._special_re = None
        if spec:
            alts = sorted(spec, key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in alts) + ")")

        self._use_joyai_pre = self.pre_name in _JOYAI_PRE_NAMES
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
        if self._use_tekken_pre:
            if _regex is not None:
                try:
                    default_pat = TEKKEN_NUM3_PRE_PATTERN if self.pre_name == "tekken-num3" else TEKKEN_PRE_PATTERN
                    return _regex.compile(pattern if isinstance(pattern, str) and pattern else default_pat)
                except Exception:
                    pass
            return None  # stdlib path: tekken_pretokenize()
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
        if self._use_joyai_pre:
            for piece in joyai_llm_pretokenize(text):
                if not piece:
                    continue
                word = "".join(_B2U[b] for b in piece.encode("utf-8"))
                out.extend(self._bpe(word))
            return out
        if self._pre is None:  # tekken without the `regex` module
            for piece in tekken_pretokenize(text, num3=(self.pre_name == "tekken-num3")):
                word = "".join(_B2U[b] for b in piece.encode("utf-8"))
                out.extend(self._bpe(word))
            return out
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

    def encode_special_spans(self, text, special_spans):
        """Encode `text` where ONLY the explicit `(start, end)` ranges in `special_spans` become special token IDs;
        all surrounding text (including literal control-token strings in user input) is encoded as ordinary BPE."""
        out = []
        if self.add_bos_token and self._bos_id is not None:
            out.append(self._bos_id)
        cursor = 0
        for s, e in special_spans:
            if s > cursor:
                out.extend(self._encode_plain(text[cursor:s]))
            tok_str = text[s:e]
            tid = self.vocab.get(tok_str)
            if tid is not None:
                out.append(int(tid))
            else:
                out.extend(self._encode_plain(tok_str))
            cursor = e
        if cursor < len(text):
            out.extend(self._encode_plain(text[cursor:]))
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
