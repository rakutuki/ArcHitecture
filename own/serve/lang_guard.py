# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Dynamic soft logit_bias Language Guard (Phase 26 / R3).

Classifies tokenizer vocabulary into non-JIS Hanzi/Bopomofo, Hangul, and Chinese-only
function words using Python standard library only (zero external dependencies).
Default is OFF (enabled=False); supports 3-layer control (kill-switch env -> config/CLI
-> per-request API override), dynamic multilingual release, conversation character
whitelisting, and lazy one-shot IPC registration (BIAS_DEF / BIAS_META).
"""
from functools import lru_cache
import os
import re
import sys
import threading

from . import qwenese_lexicon as qlex
from .env_util import is_env_disabled

DEFAULT_ZH_FUNC_WORDS = (
    "不是", "不行", "也是", "了一", "但是", "只是", "可以", "如果", "就是", "并且",
    "或者", "所以", "是一", "没有", "然后", "的一", "而且", "而是", "能够", "都是",
)

GROUP_NON_JIS = "ja_zh"
GROUP_HANGUL = "ja_ko"
GROUP_ZH_FUNC = "ja_zh_func"
GROUP_OTHER = "ja_other"
GROUP_FFFD = "ja_fffd"
GROUP_ZH_VARIANT = "ja_zh_variant"
GROUP_ZH_LEX = "ja_zh_lex"
GROUP_CHIMERA = "ja_chimera"

MAX_ALLOW_IDS = 4096

MODES = ("off", "auto", "ja", "ja-soft", "ja-hard")
_ENV_DEFAULT_MODES = ("auto", "ja", "ja-soft", "ja-hard")
_DISABLE_TOKENS = ("0", "false", "off", "no")

# ja-hard: finite hard bans (exp(-100) == 0 in fp32, no NaN risk). bare lowercase ASCII is never -inf/-100.
HARD_PENALTIES = {
    "penalty_non_jis": -100.0,
    "penalty_hangul": -100.0,
    "penalty_other_foreign": -100.0,
    "penalty_broken_fffd": -100.0,
    "penalty_zh_func": -6.0,
    "penalty_bare_lower_ascii": -4.5,
    "penalty_zh_variant": -20.0,
    "penalty_zh_lex": -8.0,
    "penalty_chimera": -20.0,
}

# ---- output-intent detection (auto mode) -------------------------------------------------------
_L_ZH = r"中国語|簡体字|繁体字|中文|北京語|普通話|普通话|汉语|漢語"
_L_KO = r"韓国語|朝鮮語|ハングル|한국어|한글|조선말"
_L_OT = r"ロシア語|キリル(?:文字|語)?|ギリシャ語|アラビア語|タイ語|ヒンディー語|ヘブライ語"
_L_ALL = "(?:%s|%s|%s)" % (_L_ZH, _L_KO, _L_OT)
_LANG_SEP = r"(?:\s*(?:と|や|、|,|・|及び|および|か|または|もしくは)\s*)"
_PAR = r"(?:[（(][^）)\n]{0,24}[）)])?"
_LANGS = r"(?P<langs>%s(?:%s%s)*)%s" % (_L_ALL, _LANG_SEP, _L_ALL, _PAR)
_TAIL_NG = r"(?!ながら|てい|てあ|られ|れ|た)"
# Only unambiguous output / translation intent releases the guard; topical mentions (":の表現", ":を使って",
# ":で書かれた", ...) never do.
_INTENT_RE = re.compile(
    _LANGS + r"(?:で(?:答え|回答|返答|出力|記述|書い|書け|話し|挨拶|訳|翻訳|作文)" + _TAIL_NG
    + r"|(?:に|へ)(?:翻訳|訳|変換|直し)"
    + r"|を(?:話し|言っ)て(?:み|くだ|くれ))")
_DE_RE = re.compile(
    _LANGS + r"で(?!は|の|ある|す|書かれ|表現され|使われ|言われ|呼ばれ|記され|綴られ|書い(?:た|てあ)"
    r"|話し(?:ながら|てい)|表現し|説明され|説明し(?:にく|てい)|まとめ(?:られ|た))")
_JA_ANSWER_RE = re.compile(
    r"日本語で(?:答え|回答|説明|解説|要約|まとめ|書い|書き|述べ|紹介|整理|論じ|教え|わかりやすく|簡潔に|やさしく|丁寧)"
    r"|日本語話者向けに")
_ZH_EN_RE = re.compile(
    r"in\s+chinese|to\s+chinese|into\s+chinese|translate.*chinese|answer\s+in\s+chinese|reply\s+in\s+chinese",
    re.IGNORECASE)
_KO_EN_RE = re.compile(
    r"in\s+korean|to\s+korean|into\s+korean|translate.*korean|answer\s+in\s+korean|reply\s+in\s+korean",
    re.IGNORECASE)
_OT_EN_RE = re.compile(
    r"(?:in|to|into)\s+(?:russian|greek|arabic|thai|hindi|hebrew)|translate.*(?:russian|greek|arabic|thai|hindi|hebrew)",
    re.IGNORECASE)
_GENERIC_ORIG_RE = re.compile(r"原文で|原語で|現地語で|原文(?:（[^）]{0,12}）)?のまま")
_MULTI_RE = re.compile(r"多言語で")
_L_LATIN = r"英語|フランス語|ドイツ語|スペイン語|イタリア語|ポルトガル語"
_EN_RELEASE_RE = re.compile(
    r"(?:%s)(?:で(?:(?!書か|れ)[^。！？\n、]){0,12}?(?:答え|回答|返答|書い|書け|訳|翻訳|出力|作成|作文|挨拶|話し)"
    r"(?!ながら|られ|れ|てい|てあ|た)"
    r"|に(?:訳|翻訳|変換|直し)|を話し(?=て(?:み|くだ|くれ)))" % _L_LATIN
    + r"|in\s+english|to\s+english|into\s+english|answer\s+in\s+english|reply\s+in\s+english|translate.*english",
    re.IGNORECASE)
_TRANSLATE_TARGET_RE = re.compile(
    r"(?:%s|%s)(?:に|へ)(?:翻訳|訳|変換|直し)|translate.*(?:to|into)\s+(?:chinese|korean|english|russian|greek|arabic|thai|hindi|hebrew)"
    % (_L_ALL, _L_LATIN), re.IGNORECASE)
_ZH_LANG_RE = re.compile(_L_ZH)
_KO_LANG_RE = re.compile(_L_KO)
_OT_LANG_RE = re.compile(_L_OT)


def _guard_env_value(env=None):
    """ARCHI_LANG_GUARD first, then ARCH_LANG_GUARD; returns lower-cased stripped value or None."""
    src = os.environ if env is None else env
    for key in ("ARCHI_LANG_GUARD", "ARCH_LANG_GUARD"):
        v = src.get(key)
        if v is not None:
            return str(v).strip().lower()
    return None


def is_kill_switched(env=None) -> bool:
    """Layer-1 kill-switch: ARCHI_LANG_GUARD / ARCH_LANG_GUARD = 0|false|off|no disables everything unconditionally."""
    v = _guard_env_value(env)
    return v is not None and v in _DISABLE_TOKENS


def env_default_mode(env=None):
    """Mode requested through the environment (auto|ja|ja-soft|ja-hard), or None."""
    v = _guard_env_value(env)
    return v if v in _ENV_DEFAULT_MODES else None


def is_v2_lex_disabled(env=None) -> bool:
    """Kill-switch for the v2 vocabulary lexicon: ARCHI_LANG_GUARD_V2_LEX / ARCH_LANG_GUARD_V2_LEX = 0|false|off|no."""
    src = os.environ if env is None else env
    for key in ("ARCHI_LANG_GUARD_V2_LEX", "ARCH_LANG_GUARD_V2_LEX"):
        v = src.get(key)
        if v is not None:
            return str(v).strip().lower() in _DISABLE_TOKENS
    return False


def is_think_lite_disabled(env=None) -> bool:
    """Kill-switch for Think-Lite (half-strength guard inside <think>): ARCHI_LANG_GUARD_THINK_LITE / ARCH_LANG_GUARD_THINK_LITE = 0|false|off|no."""
    src = os.environ if env is None else env
    for key in ("ARCHI_LANG_GUARD_THINK_LITE", "ARCH_LANG_GUARD_THINK_LITE"):
        v = src.get(key)
        if v is not None:
            return str(v).strip().lower() in _DISABLE_TOKENS
    return False


def is_debug_enabled(env=None) -> bool:
    src = os.environ if env is None else env
    for key in ("ARCHI_LANG_GUARD_DEBUG", "ARCH_LANG_GUARD_DEBUG"):
        v = src.get(key)
        if v is not None:
            return str(v).strip().lower() not in _DISABLE_TOKENS and str(v).strip() != ""
    return False


def detect_output_intent(text: str) -> dict:
    """Detect explicit output/translation/reply intent for a foreign language (topical mentions do NOT count).

    Returns {"english": bool, "zh": bool, "ko": bool, "other": bool}."""
    res = {"english": False, "zh": False, "ko": False, "other": False}
    if not text:
        return res
    ja_answer = bool(_JA_ANSWER_RE.search(text))
    if ja_answer and not _TRANSLATE_TARGET_RE.search(text):
        return res   # "日本語で説明して" without an explicit translation target: topical mentions only
    if _EN_RELEASE_RE.search(text):
        res["english"] = True
    for rx in ((_INTENT_RE,) if ja_answer else (_INTENT_RE, _DE_RE)):
        for m in rx.finditer(text):
            langs = m.group("langs")
            res["zh"] |= bool(_ZH_LANG_RE.search(langs))
            res["ko"] |= bool(_KO_LANG_RE.search(langs))
            res["other"] |= bool(_OT_LANG_RE.search(langs))
    if _ZH_EN_RE.search(text):
        res["zh"] = True
    if _KO_EN_RE.search(text):
        res["ko"] = True
    if _OT_EN_RE.search(text):
        res["other"] = True
    if _GENERIC_ORIG_RE.search(text) or _MULTI_RE.search(text):
        res["zh"] = res["ko"] = res["other"] = True
    return res


def _has_kana(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x309F or 0x30A0 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
            return True
    return False


def is_cvec_kill_switched(env=None) -> bool:
    """Shared R2 kill-switch helper for /metrics reporting."""
    return is_env_disabled("ARCHI_CVEC_ENABLE", env)


def _is_cjk_or_bopomofo_cp(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2FA1F)
        or (0x3100 <= cp <= 0x312F)
        or (0x31A0 <= cp <= 0x31BF)
    )


def _is_hangul_cp(cp: int) -> bool:
    return (
        (0xAC00 <= cp <= 0xD7AF)
        or (0x1100 <= cp <= 0x11FF)
        or (0x3130 <= cp <= 0x318F)
        or (0xA960 <= cp <= 0xA97F)
        or (0xD7B0 <= cp <= 0xD7FF)
    )


@lru_cache(maxsize=65536)
def is_non_jis_hanzi(ch: str) -> bool:
    """True if ch is a CJK ideograph / Bopomofo char NOT encodable in cp932 / JIS X 0213 (2004/2000)."""
    if not ch:
        return False
    cp = ord(ch)
    if not _is_cjk_or_bopomofo_cp(cp):
        return False
    for enc in ("cp932", "euc_jis_2004", "euc_jisx0213"):
        try:
            ch.encode(enc)
            return False
        except UnicodeEncodeError:
            continue
    return True


@lru_cache(maxsize=65536)
def is_hangul(ch: str) -> bool:
    """True if ch is a Hangul syllable or Jamo character."""
    return bool(ch) and _is_hangul_cp(ord(ch))


_OTHER_RANGES = (
    (0x0370, 0x03FF), (0x0400, 0x052F), (0x0530, 0x058F), (0x0590, 0x05FF), (0x0600, 0x06FF),
    (0x0900, 0x097F), (0x0980, 0x0D7F), (0x0E00, 0x0E7F), (0x0E80, 0x0EFF), (0x10A0, 0x10FF),
    (0x1780, 0x17FF),
)


@lru_cache(maxsize=65536)
def is_other_foreign(ch: str) -> bool:
    """True for Cyrillic/Greek/Hebrew/Arabic/Indic/Thai/Lao/Khmer/Georgian/Armenian characters."""
    if not ch:
        return False
    cp = ord(ch)
    for lo, hi in _OTHER_RANGES:
        if lo <= cp <= hi:
            return True
    return False


@lru_cache(maxsize=65536)
def is_ja_end_char(ch: str) -> bool:
    """True for Hiragana / Katakana / JIS kanji (a char after which a bare ASCII subword is a Japanese-glued stray)."""
    if not ch:
        return False
    cp = ord(ch)
    if 0x3040 <= cp <= 0x309F or 0x30A0 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
        return True
    return _is_cjk_or_bopomofo_cp(cp) and not (0x3100 <= cp <= 0x312F or 0x31A0 <= cp <= 0x31BF) \
        and not is_non_jis_hanzi(ch)


def compress_id_ranges(ids) -> str:
    """Compress sorted unique non-negative ints into 'a,b-c,d' format (or '-' when empty)."""
    uniq = sorted({int(i) for i in ids if int(i) >= 0})
    if not uniq:
        return "-"
    parts = []
    lo = hi = uniq[0]
    for x in uniq[1:]:
        if x == hi + 1:
            hi = x
        else:
            parts.append(f"{lo}-{hi}" if hi > lo else str(lo))
            lo = hi = x
    parts.append(f"{lo}-{hi}" if hi > lo else str(lo))
    return ",".join(parts)


def _unwrap_tokenizer(tok):
    """Unwrap LockedTokenizer or similar thin wrappers to access underlying BpeTokenizer."""
    cur = tok
    for _ in range(4):
        inner = getattr(cur, "_t", None)
        if inner is None:
            break
        cur = inner
    return cur


def _token_raw_bytes(tok, tid: int, raw_str: str) -> bytes:
    """Reconstruct exact UTF-8 byte sequence for a single vocabulary entry."""
    if hasattr(tok, "token_to_bytes"):
        return tok.token_to_bytes(tid)
    # Fallback for custom/mock tokenizers without token_to_bytes()
    return raw_str.encode("utf-8")


class VocabClassification:
    """Immutable vocabulary classification built lazily once from a tokenizer."""

    def __init__(
        self,
        non_jis_ids,
        hangul_ids,
        zh_func_ids,
        think_end_id: int,
        fence_ids,
        bt1_ids,
        bt2_ids,
        char_to_zh_tokens,
        zh_token_chars,
        char_to_ko_tokens,
        ko_token_chars,
        think_start_id: int = -1,
        other_foreign_ids=(),
        broken_fffd_ids=(),
        bare_lower_ascii_ids=(),
        ends_ja_ids=(),
        char_to_other_tokens=None,
        other_token_chars=None,
        zh_variant_ids=(),
        zh_lex_ids=(),
        hangul_fragment_ids=(),
        chimera_ids=(),
        space_en_func_ids=(),
        ctx_bias_ids=None,
        v2_lex_enabled: bool = False,
    ):
        self.non_jis_ids = sorted(set(non_jis_ids))
        self.hangul_ids = sorted(set(hangul_ids))
        self.zh_func_ids = sorted(set(zh_func_ids))
        self.think_end_id = int(think_end_id)
        self.think_start_id = int(think_start_id)
        self.fence_ids = sorted(set(fence_ids))
        self.bt1_ids = sorted(set(bt1_ids))
        self.bt2_ids = sorted(set(bt2_ids))
        self.other_foreign_ids = sorted(set(other_foreign_ids))
        self.broken_fffd_ids = sorted(set(broken_fffd_ids))
        self.bare_lower_ascii_ids = sorted(set(bare_lower_ascii_ids))
        self.ends_ja_ids = sorted(set(ends_ja_ids))
        self.char_to_zh_tokens = char_to_zh_tokens
        self.zh_token_chars = zh_token_chars
        self.char_to_ko_tokens = char_to_ko_tokens
        self.ko_token_chars = ko_token_chars
        self.char_to_other_tokens = char_to_other_tokens if char_to_other_tokens is not None else {}
        self.other_token_chars = other_token_chars if other_token_chars is not None else {}

        self.non_jis_ranges = compress_id_ranges(self.non_jis_ids)
        self.hangul_ranges = compress_id_ranges(self.hangul_ids)
        self.zh_func_ranges = compress_id_ranges(self.zh_func_ids)
        self.fence_ranges = compress_id_ranges(self.fence_ids)
        self.bt1_ranges = compress_id_ranges(self.bt1_ids)
        self.bt2_ranges = compress_id_ranges(self.bt2_ids)
        self.other_foreign_ranges = compress_id_ranges(self.other_foreign_ids)
        self.broken_fffd_ranges = compress_id_ranges(self.broken_fffd_ids)
        self.bare_lower_ascii_ranges = compress_id_ranges(self.bare_lower_ascii_ids)
        self.ends_ja_ranges = compress_id_ranges(self.ends_ja_ids)
        self.zh_variant_ids = sorted(set(zh_variant_ids))
        self.zh_lex_ids = sorted(set(zh_lex_ids))
        self.hangul_fragment_ids = sorted(set(hangul_fragment_ids))
        self.chimera_ids = sorted(set(chimera_ids))
        self.space_en_func_ids = sorted(set(space_en_func_ids))
        if ctx_bias_ids is None:
            ctx_bias_ids = set(self.bare_lower_ascii_ids) | set(self.space_en_func_ids)
        self.ctx_bias_ids = sorted(set(ctx_bias_ids))
        self.v2_lex_enabled = bool(v2_lex_enabled)
        self.zh_variant_ranges = compress_id_ranges(self.zh_variant_ids)
        self.zh_lex_ranges = compress_id_ranges(self.zh_lex_ids)
        self.chimera_ranges = compress_id_ranges(self.chimera_ids)
        self.space_en_func_ranges = compress_id_ranges(self.space_en_func_ids)
        self.ctx_bias_ranges = compress_id_ranges(self.ctx_bias_ids)
        self._zh_variant_set = frozenset(self.zh_variant_ids)
        self._zh_lex_set = frozenset(self.zh_lex_ids)
        self._chimera_set = frozenset(self.chimera_ids)
        self._space_en_set = frozenset(self.space_en_func_ids)
        self._bare_set = frozenset(self.bare_lower_ascii_ids)
        self._non_jis_set = frozenset(self.non_jis_ids)
        self._hangul_set = frozenset(self.hangul_ids)
        self._other_set = frozenset(self.other_foreign_ids)

    def counts(self) -> dict:
        return {
            "non_jis_hanzi": len(self.non_jis_ids),
            "hangul": len(self.hangul_ids),
            "zh_func_words": len(self.zh_func_ids),
        }

    def counts_ext(self) -> dict:
        return {
            "other_foreign": len(self.other_foreign_ids),
            "broken_fffd": len(self.broken_fffd_ids),
            "bare_lower_ascii": len(self.bare_lower_ascii_ids),
            "ends_ja": len(self.ends_ja_ids),
            "zh_variant": len(self.zh_variant_ids),
            "zh_lex": len(self.zh_lex_ids),
            "hangul_fragments": len(self.hangul_fragment_ids),
            "chimera": len(self.chimera_ids),
            "space_en_func": len(self.space_en_func_ids),
        }

    @staticmethod
    def _whitelist(char_map, tok_chars, chars) -> set:
        allow = set()
        if not chars:
            return allow
        cand = set()
        for ch in chars:
            tids = char_map.get(ch)
            if tids:
                cand.update(tids)
        for tid in cand:
            req = tok_chars.get(tid)
            if req and req.issubset(chars):
                allow.add(tid)
        return allow

    def whitelist_ids(self, zh_chars: set, ko_chars: set, include_zh: bool, include_ko: bool,
                      limit: int = MAX_ALLOW_IDS, other_chars=None, include_other: bool = False) -> list:
        """Compute token IDs whose non-Japanese characters are all present in the conversation."""
        allow = set()
        if include_zh:
            allow |= self._whitelist(self.char_to_zh_tokens, self.zh_token_chars, zh_chars)
        if include_ko:
            allow |= self._whitelist(self.char_to_ko_tokens, self.ko_token_chars, ko_chars)
        if include_other:
            allow |= self._whitelist(self.char_to_other_tokens, self.other_token_chars, other_chars)
        if not allow:
            return []
        res = sorted(allow)
        return res[:limit] if len(res) > limit else res


def classify_tokenizer(tok, zh_func_words=DEFAULT_ZH_FUNC_WORDS, v2_lex: bool = True) -> VocabClassification:
    """Classify tokenizer vocabulary once using standard library codecs only."""
    raw_tok = _unwrap_tokenizer(tok)
    id_to_token = getattr(raw_tok, "id_to_token", None)
    if not isinstance(id_to_token, dict):
        vocab = getattr(raw_tok, "vocab", None)
        id_to_token = {int(i): str(t) for t, i in vocab.items()} if isinstance(vocab, dict) else {}

    special_toks = set(getattr(raw_tok, "_special_tokens", ()) or ())
    special_ids_map = getattr(raw_tok, "special_ids", None) or {}
    protected_ids = set(int(i) for i in (getattr(raw_tok, "eos_ids", ()) or ()))
    for v in special_ids_map.values():
        try:
            protected_ids.add(int(v))
        except (TypeError, ValueError):
            pass
    vocab_map = getattr(raw_tok, "vocab", None) or {}
    for st in special_toks:
        if st in vocab_map:
            protected_ids.add(int(vocab_map[st]))

    think_end_id = -1
    if "</think>" in special_ids_map:
        think_end_id = int(special_ids_map["</think>"])
    elif "</think>" in vocab_map:
        think_end_id = int(vocab_map["</think>"])

    think_start_id = -1
    if "<think>" in special_ids_map:
        think_start_id = int(special_ids_map["<think>"])
    elif "<think>" in vocab_map:
        think_start_id = int(vocab_map["<think>"])

    zh_func_set = {w for w in (zh_func_words or ()) if isinstance(w, str) and w}

    non_jis_ids = []
    hangul_ids = []
    zh_func_ids = []
    fence_ids = []
    bt1_ids = []
    bt2_ids = []
    char_to_zh_tokens = {}
    zh_token_chars = {}
    char_to_ko_tokens = {}
    ko_token_chars = {}
    other_foreign_ids = []
    broken_fffd_ids = []
    bare_lower_ascii_ids = []
    ends_ja_ids = []
    char_to_other_tokens = {}
    other_token_chars = {}
    zh_variant_ids = []
    zh_lex_ids = []
    hangul_fragment_ids = []
    chimera_ids = []
    space_en_func_ids = []

    for tid, tok_str in id_to_token.items():
        tid = int(tid)
        if tid < 0 or tid in protected_ids or tok_str in special_toks:
            continue
        raw_bytes = _token_raw_bytes(raw_tok, tid, tok_str)
        if not raw_bytes:
            continue
        try:
            text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            # Incomplete multi-byte UTF-8 fragment: stays protected unless it can only start a Hangul syllable.
            if v2_lex and qlex.is_hangul_utf8_fragment(raw_bytes):
                hangul_ids.append(tid)
                hangul_fragment_ids.append(tid)
            continue
        if not text:
            continue

        if "\ufffd" in text:
            broken_fffd_ids.append(tid)
        if "a" <= text[0] <= "z":
            bare_lower_ascii_ids.append(tid)
        if is_ja_end_char(text[-1]):
            ends_ja_ids.append(tid)
        other_chars = {ch for ch in text if is_other_foreign(ch)}
        if other_chars:
            other_foreign_ids.append(tid)
            other_token_chars[tid] = frozenset(other_chars)
            for ch in other_chars:
                char_to_other_tokens.setdefault(ch, []).append(tid)

        # Code-fence / backtick metadata (independent of script classification)
        if "`" in text:
            fence_cnt = text.count("```")
            if fence_cnt % 2 == 1:
                fence_ids.append(tid)
            else:
                rem = text.replace("```", "")
                if rem.endswith("``"):
                    bt2_ids.append(tid)
                elif rem.endswith("`"):
                    bt1_ids.append(tid)

        zh_chars = {ch for ch in text if is_non_jis_hanzi(ch)}
        ko_chars = {ch for ch in text if is_hangul(ch)}

        if zh_chars:
            non_jis_ids.append(tid)
            zh_token_chars[tid] = frozenset(zh_chars)
            for ch in zh_chars:
                char_to_zh_tokens.setdefault(ch, []).append(tid)

        if ko_chars:
            hangul_ids.append(tid)
            ko_token_chars[tid] = frozenset(ko_chars)
            for ch in ko_chars:
                char_to_ko_tokens.setdefault(ch, []).append(tid)

        if not zh_chars and not ko_chars and zh_func_set:
            stripped = text.strip()
            if stripped in zh_func_set:
                zh_func_ids.append(tid)

        if (v2_lex and not zh_chars and not ko_chars and not other_chars
                and "\ufffd" not in text):
            if qlex.is_space_en_func_token(text):
                space_en_func_ids.append(tid)
            if qlex.is_kana_ascii_chimera(text):
                chimera_ids.append(tid)
            if qlex.is_ja_zh_variant_token(text):
                zh_variant_ids.append(tid)
            elif text.strip() not in zh_func_set and qlex.is_ja_zh_lex_token(text):
                zh_lex_ids.append(tid)

    return VocabClassification(
        non_jis_ids=non_jis_ids,
        hangul_ids=hangul_ids,
        zh_func_ids=zh_func_ids,
        think_end_id=think_end_id,
        fence_ids=fence_ids,
        bt1_ids=bt1_ids,
        bt2_ids=bt2_ids,
        char_to_zh_tokens=char_to_zh_tokens,
        zh_token_chars=zh_token_chars,
        char_to_ko_tokens=char_to_ko_tokens,
        ko_token_chars=ko_token_chars,
        think_start_id=think_start_id,
        other_foreign_ids=other_foreign_ids,
        broken_fffd_ids=broken_fffd_ids,
        bare_lower_ascii_ids=bare_lower_ascii_ids,
        ends_ja_ids=ends_ja_ids,
        char_to_other_tokens=char_to_other_tokens,
        other_token_chars=other_token_chars,
        zh_variant_ids=zh_variant_ids,
        zh_lex_ids=zh_lex_ids,
        hangul_fragment_ids=hangul_fragment_ids,
        chimera_ids=chimera_ids,
        space_en_func_ids=space_en_func_ids,
        ctx_bias_ids=set(bare_lower_ascii_ids) | set(space_en_func_ids),
        v2_lex_enabled=bool(v2_lex),
    )


def _msg_text(msg) -> str:
    """Extract plain text content from an OpenAI-style chat message dict."""
    if not isinstance(msg, dict):
        return ""
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for p in c:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return ""


def _parse_mode_str(val) -> str:
    if isinstance(val, bool):
        return "auto" if val else "off"
    if isinstance(val, str):
        m = val.strip().lower()
        if m in MODES:
            return m
    raise ValueError(f"lang_guard mode must be one of 'off', 'auto', 'ja', 'ja-soft', 'ja-hard', not {val!r}")


class LangGuardConfig:
    """Validated default configuration for Language Guard (defaults strictly OFF)."""

    def __init__(
        self,
        enabled: bool = False,
        mode: str = "off",
        penalty_non_jis: float = -5.0,
        penalty_hangul: float = -5.0,
        penalty_zh_func: float = -3.5,
        exempt_thinking: bool = True,
        exempt_code_block: bool = True,
        whitelist_conversation_chars: bool = True,
        relax_consecutive_hits: int = 0,
        zh_func_words=DEFAULT_ZH_FUNC_WORDS,
        penalty_other_foreign: float = -4.5,
        penalty_broken_fffd: float = -10.0,
        penalty_bare_lower_ascii: float = -3.0,
        mode_explicit: bool = False,
        think_guard=None,
        penalty_zh_variant: float = -4.5,
        penalty_zh_lex: float = -3.5,
        penalty_chimera: float = -4.5,
    ):
        self.enabled = bool(enabled)
        self.mode = _parse_mode_str(mode) if self.enabled else "off"
        if self.enabled and self.mode == "off":
            self.mode = "auto"
        self.mode_explicit = bool(mode_explicit)
        self.penalty_non_jis = float(penalty_non_jis)
        self.penalty_hangul = float(penalty_hangul)
        self.penalty_zh_func = float(penalty_zh_func)
        self.penalty_other_foreign = float(penalty_other_foreign)
        self.penalty_broken_fffd = float(penalty_broken_fffd)
        self.penalty_bare_lower_ascii = float(penalty_bare_lower_ascii)
        self.penalty_zh_variant = float(penalty_zh_variant)
        self.penalty_zh_lex = float(penalty_zh_lex)
        self.penalty_chimera = float(penalty_chimera)
        self.exempt_thinking = bool(exempt_thinking)
        self.exempt_code_block = bool(exempt_code_block)
        self.whitelist_conversation_chars = bool(whitelist_conversation_chars)
        self.relax_consecutive_hits = max(0, int(relax_consecutive_hits))
        self.zh_func_words = tuple(zh_func_words) if zh_func_words is not None else DEFAULT_ZH_FUNC_WORDS
        # think_guard: None = follow exempt_thinking; True = also guard inside <think> (bias_phase=always)
        self.think_guard = None if think_guard is None else bool(think_guard)

    @classmethod
    def from_dict(cls, raw, cli_mode=None, cli_think=None):
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f'"lang_guard" config must be an object, not {type(raw).__name__}')
        enabled = bool(raw.get("enabled", False))
        mode = raw.get("mode", "auto" if enabled else "off")
        # a JSON block of enabled=false / mode=off is the shipped example, i.e. "not explicitly set"
        explicit = enabled or str(mode).strip().lower() not in ("off", "")
        if cli_mode is not None:
            m = _parse_mode_str(cli_mode)
            enabled = (m != "off")
            mode = m
            explicit = True
        think = raw.get("think_guard")
        if cli_think is not None:
            think = bool(cli_think)
        return cls(
            enabled=enabled,
            mode=mode,
            penalty_non_jis=float(raw.get("penalty_non_jis", -5.0)),
            penalty_hangul=float(raw.get("penalty_hangul", -5.0)),
            penalty_zh_func=float(raw.get("penalty_zh_func", -3.5)),
            exempt_thinking=bool(raw.get("exempt_thinking", True)),
            exempt_code_block=bool(raw.get("exempt_code_block", True)),
            whitelist_conversation_chars=bool(raw.get("whitelist_conversation_chars", True)),
            relax_consecutive_hits=int(raw.get("relax_consecutive_hits", 0)),
            zh_func_words=raw.get("zh_func_words", DEFAULT_ZH_FUNC_WORDS),
            penalty_other_foreign=float(raw.get("penalty_other_foreign", -4.5)),
            penalty_broken_fffd=float(raw.get("penalty_broken_fffd", -10.0)),
            penalty_bare_lower_ascii=float(raw.get("penalty_bare_lower_ascii", -3.0)),
            mode_explicit=explicit,
            think_guard=think,
            penalty_zh_variant=float(raw.get("penalty_zh_variant", -4.5)),
            penalty_zh_lex=float(raw.get("penalty_zh_lex", -3.5)),
            penalty_chimera=float(raw.get("penalty_chimera", -4.5)),
        )


def _extract_req_override(req):
    """Extract per-request lang_guard override from top-level or extra_body."""
    if not isinstance(req, dict):
        return None, False
    if "lang_guard" in req and req["lang_guard"] is not None:
        return req["lang_guard"], True
    eb = req.get("extra_body")
    if isinstance(eb, dict) and "lang_guard" in eb and eb["lang_guard"] is not None:
        return eb["lang_guard"], True
    return None, False


class LangGuardManager:
    """Thread-safe controller handling lazy classification, lazy IPC registration, and per-request resolution."""

    def __init__(self, tok, cfg=None, engine_env=None, cvec_cfg=None):
        self._tok = tok
        self.cfg = cfg if isinstance(cfg, LangGuardConfig) else LangGuardConfig.from_dict(cfg)
        self._engine_env = dict(engine_env) if isinstance(engine_env, dict) else {}
        self._cvec_cfg = dict(cvec_cfg) if isinstance(cvec_cfg, dict) else {}
        self._mu = threading.Lock()
        self._cls = None
        self._cls_v2_lex = None
        self._registered_proc_key = None
        self._registered = False
        self._stats = {
            "requests_guarded": 0,
            "requests_auto_released_zh": 0,
            "requests_auto_released_ko": 0,
            "requests_auto_released_other": 0,
            "requests_auto_skipped": 0,
            "requests_overridden": 0,
            "cvec_requests_steered": 0,
            "radicals_folded": 0,
        }

    def _merged_env(self, env=None):
        if env is not None:
            return env
        if not self._engine_env:
            return os.environ
        m = dict(os.environ)
        m.update(self._engine_env)
        return m

    def kill_switched(self, env=None) -> bool:
        return is_kill_switched(self._merged_env(env))

    def cvec_kill_switched(self, env=None) -> bool:
        return is_cvec_kill_switched(self._merged_env(env))

    def effective_mode(self, env=None) -> str:
        """Configured mode, or the ARCHI_LANG_GUARD / ARCH_LANG_GUARD default when the config did not set one."""
        e = self._merged_env(env)
        if is_kill_switched(e):
            return "off"
        if self.cfg.enabled:
            return self.cfg.mode
        if not self.cfg.mode_explicit:
            return env_default_mode(e) or "off"
        return "off"

    def radical_fold_enabled(self, env=None) -> bool:
        from . import radical_fold as rf
        return rf.is_radical_fold_enabled(self._merged_env(env))

    def note_radicals_folded(self, n: int) -> None:
        if n:
            with self._mu:
                self._stats["radicals_folded"] += int(n)

    def v2_lex_disabled(self, env=None) -> bool:
        return is_v2_lex_disabled(self._merged_env(env))

    def think_lite_disabled(self, env=None) -> bool:
        return is_think_lite_disabled(self._merged_env(env))

    def _ensure_classified(self, env=None) -> VocabClassification:
        v2 = not self.v2_lex_disabled(env)
        with self._mu:
            if self._cls is None or self._cls_v2_lex != v2:
                self._cls = classify_tokenizer(self._tok, self.cfg.zh_func_words, v2_lex=v2)
                self._cls_v2_lex = v2
            return self._cls

    def warmup(self, engine=None) -> None:
        """Called at startup ONLY when the guard is enabled (never when default OFF)."""
        if self.effective_mode() == "off":
            return
        self._ensure_classified()
        ready = getattr(engine, "ready", None)
        if engine is not None and ready is not None and ready.is_set():
            self.ensure_registered(engine)

    def ensure_registered(self, engine) -> bool:
        """Send BIAS_DEF / BIAS_META (/ BIAS_CTX) once per engine process lifetime (lazy, idempotent)."""
        if engine is None or self.kill_switched():
            return False
        info = getattr(engine, "info", None) or {}
        if not info.get("bias_def"):
            return False
        if not hasattr(engine, "define_bias_group") or not hasattr(engine, "define_bias_meta"):
            return False

        proc_key = (id(engine), id(getattr(engine, "proc", None)))
        with self._mu:
            if self._registered and self._registered_proc_key == proc_key:
                return True
        cls = self._ensure_classified()
        c = self.cfg
        engine.define_bias_group(GROUP_NON_JIS, c.penalty_non_jis, cls.non_jis_ranges)
        engine.define_bias_group(GROUP_HANGUL, c.penalty_hangul, cls.hangul_ranges)
        engine.define_bias_group(GROUP_ZH_FUNC, c.penalty_zh_func, cls.zh_func_ranges)
        engine.define_bias_group(GROUP_OTHER, c.penalty_other_foreign, cls.other_foreign_ranges)
        engine.define_bias_group(GROUP_FFFD, c.penalty_broken_fffd, cls.broken_fffd_ranges)
        for gname, pen, ids, rng in (
                (GROUP_ZH_VARIANT, c.penalty_zh_variant, cls.zh_variant_ids, cls.zh_variant_ranges),
                (GROUP_ZH_LEX, c.penalty_zh_lex, cls.zh_lex_ids, cls.zh_lex_ranges),
                (GROUP_CHIMERA, c.penalty_chimera, cls.chimera_ids, cls.chimera_ranges)):
            if ids:
                engine.define_bias_group(gname, pen, rng)
        if info.get("bias_ctx") and hasattr(engine, "define_bias_ctx"):
            engine.define_bias_meta(
                think_end=cls.think_end_id,
                fence=cls.fence_ranges,
                bt1=cls.bt1_ranges,
                bt2=cls.bt2_ranges,
                think_start=cls.think_start_id,
                ends_ja=cls.ends_ja_ranges,
            )
            engine.define_bias_ctx(c.penalty_bare_lower_ascii, cls.ctx_bias_ranges)
        else:
            engine.define_bias_meta(
                think_end=cls.think_end_id,
                fence=cls.fence_ranges,
                bt1=cls.bt1_ranges,
                bt2=cls.bt2_ranges,
            )
        with self._mu:
            self._registered = True
            self._registered_proc_key = proc_key
        return True

    def resolve_request(self, req, messages, thinking: bool, internal_keepwarm: bool = False, env=None,
                        prompt_ids=None, structured_json: bool = False, engine_supports_ctx: bool = False,
                        engine_supports_think_lite: bool = False):
        """Return dict of GEN bias_* keys for this request, or None when inactive/bypassed."""
        if internal_keepwarm or self.kill_switched(env):
            return None

        raw_ov, has_ov = _extract_req_override(req)
        mode = self.effective_mode(env)
        exempt_thinking = self.cfg.exempt_thinking
        exempt_thinking_explicit = False
        if self.cfg.think_guard:
            exempt_thinking = False
        exempt_code_block = self.cfg.exempt_code_block
        whitelist_chars = self.cfg.whitelist_conversation_chars
        relax_run = self.cfg.relax_consecutive_hits
        pens = {
            "penalty_non_jis": self.cfg.penalty_non_jis,
            "penalty_hangul": self.cfg.penalty_hangul,
            "penalty_zh_func": self.cfg.penalty_zh_func,
            "penalty_other_foreign": self.cfg.penalty_other_foreign,
            "penalty_broken_fffd": self.cfg.penalty_broken_fffd,
            "penalty_bare_lower_ascii": self.cfg.penalty_bare_lower_ascii,
            "penalty_zh_variant": self.cfg.penalty_zh_variant,
            "penalty_zh_lex": self.cfg.penalty_zh_lex,
            "penalty_chimera": self.cfg.penalty_chimera,
        }

        pen_ov = {}
        if has_ov:
            if isinstance(raw_ov, dict):
                if "mode" in raw_ov and raw_ov["mode"] is not None:
                    mode = _parse_mode_str(raw_ov["mode"])
                elif "enabled" in raw_ov:
                    mode = "auto" if bool(raw_ov["enabled"]) else "off"
                elif mode == "off":
                    mode = "auto"
                if "exempt_thinking" in raw_ov:
                    exempt_thinking = bool(raw_ov["exempt_thinking"])
                    exempt_thinking_explicit = True
                if "exempt_code_block" in raw_ov:
                    exempt_code_block = bool(raw_ov["exempt_code_block"])
                if "whitelist_conversation_chars" in raw_ov:
                    whitelist_chars = bool(raw_ov["whitelist_conversation_chars"])
                if "relax_consecutive_hits" in raw_ov:
                    rv = raw_ov["relax_consecutive_hits"]
                    if isinstance(rv, bool) or not isinstance(rv, int) or rv < 0:
                        raise ValueError(f"lang_guard.relax_consecutive_hits must be int >= 0, not {rv!r}")
                    relax_run = rv
                for k in pens:
                    if k in raw_ov:
                        pen_ov[k] = float(raw_ov[k])
            else:
                mode = _parse_mode_str(raw_ov)
            with self._mu:
                self._stats["requests_overridden"] += 1

        if mode == "off":
            return None

        if mode == "ja-hard":
            pens.update(HARD_PENALTIES)
        pens.update(pen_ov)

        # Output-intent release (mode == "auto" only; ja / ja-soft / ja-hard force the guard)
        release_zh = release_ko = release_other = False
        if mode == "auto":
            last_user_txt = ""
            sys_texts = []
            for m in messages or []:
                if not isinstance(m, dict):
                    continue
                r = m.get("role")
                if r == "user":
                    last_user_txt = _msg_text(m)
                elif r in ("system", "developer"):
                    sys_texts.append(_msg_text(m))
            # Not a Japanese-expecting request (no kana): pure English / Chinese / Korean / code pass untouched.
            if not _has_kana(last_user_txt):
                with self._mu:
                    self._stats["requests_auto_skipped"] += 1
                return None
            probe_txt = last_user_txt + ("\n" + "\n".join(sys_texts) if sys_texts else "")
            intent = detect_output_intent(probe_txt)
            if intent["english"]:
                with self._mu:
                    self._stats["requests_auto_skipped"] += 1
                return None
            release_zh, release_ko, release_other = intent["zh"], intent["ko"], intent["other"]
            if release_zh or release_ko or release_other:
                with self._mu:
                    if release_zh:
                        self._stats["requests_auto_released_zh"] += 1
                    if release_ko:
                        self._stats["requests_auto_released_ko"] += 1
                    if release_other:
                        self._stats["requests_auto_released_other"] += 1

        cls = self._ensure_classified(env)

        def _fmt_grp(name: str, key: str, default_pen: float) -> str:
            pen = pens[key]
            if pen != default_pen:
                return f"{name}:{pen:g}"
            return name

        groups = []
        include_zh = not release_zh
        include_ko = not release_ko
        include_other = not release_other
        if include_zh and cls.non_jis_ids:
            groups.append(_fmt_grp(GROUP_NON_JIS, "penalty_non_jis", self.cfg.penalty_non_jis))
        if include_ko and cls.hangul_ids:
            groups.append(_fmt_grp(GROUP_HANGUL, "penalty_hangul", self.cfg.penalty_hangul))
        if include_zh and cls.zh_func_ids:
            groups.append(_fmt_grp(GROUP_ZH_FUNC, "penalty_zh_func", self.cfg.penalty_zh_func))
        if include_zh and cls.zh_variant_ids:
            groups.append(_fmt_grp(GROUP_ZH_VARIANT, "penalty_zh_variant", self.cfg.penalty_zh_variant))
        if include_zh and cls.zh_lex_ids:
            groups.append(_fmt_grp(GROUP_ZH_LEX, "penalty_zh_lex", self.cfg.penalty_zh_lex))
        if include_other and cls.other_foreign_ids:
            groups.append(_fmt_grp(GROUP_OTHER, "penalty_other_foreign", self.cfg.penalty_other_foreign))
        if cls.broken_fffd_ids:
            groups.append(_fmt_grp(GROUP_FFFD, "penalty_broken_fffd", self.cfg.penalty_broken_fffd))
        if cls.chimera_ids:
            groups.append(_fmt_grp(GROUP_CHIMERA, "penalty_chimera", self.cfg.penalty_chimera))

        pen_bare = pens["penalty_bare_lower_ascii"]
        use_ctx = bool(engine_supports_ctx and not structured_json and pen_bare != 0.0)

        if not groups and not use_ctx:
            return None

        # Allow list: conversation characters + token ids already present in the prompt
        allow = set()
        if whitelist_chars and messages:
            conv_zh, conv_ko, conv_ot = set(), set(), set()
            for m in messages:
                if not isinstance(m, dict):
                    continue
                if m.get("role") in ("system", "developer", "user", "tool"):
                    for ch in _msg_text(m):
                        if include_zh and is_non_jis_hanzi(ch):
                            conv_zh.add(ch)
                        elif include_ko and is_hangul(ch):
                            conv_ko.add(ch)
                        elif include_other and is_other_foreign(ch):
                            conv_ot.add(ch)
            if conv_zh or conv_ko or conv_ot:
                allow.update(cls.whitelist_ids(conv_zh, conv_ko, include_zh, include_ko,
                                               other_chars=conv_ot, include_other=include_other))
        if prompt_ids:
            pen_sets = []
            if include_zh:
                pen_sets.append(cls._non_jis_set)
            if include_ko:
                pen_sets.append(cls._hangul_set)
            if include_other:
                pen_sets.append(cls._other_set)
            if include_zh:
                pen_sets.append(cls._zh_variant_set)
                pen_sets.append(cls._zh_lex_set)
            if cls.chimera_ids:
                pen_sets.append(cls._chimera_set)
            if use_ctx:
                pen_sets.append(cls._bare_set)
                pen_sets.append(cls._space_en_set)
            if pen_sets:
                seen = set()
                for t in prompt_ids:
                    try:
                        seen.add(int(t))
                    except (TypeError, ValueError):
                        continue
                for ps in pen_sets:
                    allow.update(seen & ps)
        allow_ranges = ""
        if allow:
            ids = sorted(allow)
            if len(ids) > MAX_ALLOW_IDS:
                ids = ids[:MAX_ALLOW_IDS]
            allow_ranges = compress_id_ranges(ids)

        with self._mu:
            self._stats["requests_guarded"] += 1

        if not (thinking and exempt_thinking):
            bias_phase = "always"
        elif exempt_thinking_explicit:
            bias_phase = "after_think"
        elif engine_supports_think_lite and not self.think_lite_disabled(env):
            bias_phase = "think_lite"
        else:
            bias_phase = "after_think"
        plan = {
            "bias_phase": bias_phase,
            "bias_code_exempt": bool(exempt_code_block),
            "bias_relax_run": int(relax_run),
        }
        if groups:
            plan["bias_groups"] = ",".join(groups)
        if use_ctx:
            plan["bias_ctx_pen"] = f"{pen_bare:g}"
        if allow_ranges and allow_ranges != "-":
            plan["bias_allow"] = allow_ranges
        if is_debug_enabled(self._merged_env(env)):
            sys.stderr.write(
                "[lang_guard] mode=%s groups=%s ctx=%s allow=%s phase=%s released(zh=%s ko=%s other=%s)\n" % (
                    mode, plan.get("bias_groups", "-"), plan.get("bias_ctx_pen", "-"),
                    "yes" if "bias_allow" in plan else "no", plan["bias_phase"],
                    release_zh, release_ko, release_other))
        return plan

    def metrics(self, engine_info=None, env=None) -> dict:
        """Build the unified /metrics v2 `runtime_control` section (R3 + Phase 27 R2 schema)."""
        info = engine_info if isinstance(engine_info, dict) else {}
        ks = self.kill_switched(env)
        cvec_ks = self.cvec_kill_switched(env)
        mode = self.effective_mode(env)
        with self._mu:
            counts = self._cls.counts() if self._cls is not None else {
                "non_jis_hanzi": 0, "hangul": 0, "zh_func_words": 0,
            }
            counts_ext = self._cls.counts_ext() if self._cls is not None else {
                "other_foreign": 0, "broken_fffd": 0, "bare_lower_ascii": 0, "ends_ja": 0,
                "zh_variant": 0, "zh_lex": 0, "hangul_fragments": 0, "chimera": 0, "space_en_func": 0,
            }
            reg = bool(self._registered)
            st = dict(self._stats)
        return {
            "lang_guard": {
                "enabled": bool(mode != "off" and not ks),
                "kill_switch": ks,
                "mode": "off" if ks else mode,
                "registered": reg,
                "v2_lex_enabled": not self.v2_lex_disabled(env),
                "think_lite_enabled": not self.think_lite_disabled(env),
                "vocab_counts": counts,
                "vocab_counts_ext": counts_ext,
                "requests_guarded": st["requests_guarded"],
                "requests_auto_released_zh": st["requests_auto_released_zh"],
                "requests_auto_released_ko": st["requests_auto_released_ko"],
                "requests_auto_released_other": st["requests_auto_released_other"],
                "requests_auto_skipped": st["requests_auto_skipped"],
                "requests_overridden": st["requests_overridden"],
                "radical_fold_enabled": self.radical_fold_enabled(env),
                "radicals_folded": st["radicals_folded"],
            },
            "control_vector": {
                "enabled": bool(self._cvec_cfg.get("enabled", False) and not cvec_ks),
                "loaded": bool(info.get("cvec_loaded", 0)),
                "kill_switch": cvec_ks,
                "mode": str(self._cvec_cfg.get("mode", "project")),
                "layers": list(self._cvec_cfg.get("layers", [])),
                "default_scale": float(self._cvec_cfg.get("default_scale", 0.0)),
                "requests_steered": st["cvec_requests_steered"],
            },
        }
