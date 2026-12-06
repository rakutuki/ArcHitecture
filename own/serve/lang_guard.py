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
import threading

DEFAULT_ZH_FUNC_WORDS = (
    "不是", "不行", "也是", "了一", "但是", "只是", "可以", "如果", "就是", "并且",
    "或者", "所以", "是一", "没有", "然后", "的一", "而且", "而是", "能够", "都是",
)

GROUP_NON_JIS = "ja_zh"
GROUP_HANGUL = "ja_ko"
GROUP_ZH_FUNC = "ja_zh_func"

MAX_ALLOW_IDS = 2048

_ZH_EXPLICIT_RE = re.compile(
    r"(?:中国語|簡体字|繁体字|中文|汉语|漢語|普通话|普通話)"
    r"|(?:in\s+chinese|to\s+chinese|chinese\s+translation|answer\s+in\s+chinese|reply\s+in\s+chinese)",
    re.IGNORECASE,
)
_KO_EXPLICIT_RE = re.compile(
    r"(?:韓国語|朝鮮語|ハングル|한국어|조선말|한글)"
    r"|(?:in\s+korean|to\s+korean|korean\s+translation|answer\s+in\s+korean|reply\s+in\s+korean)",
    re.IGNORECASE,
)


def is_kill_switched(env=None) -> bool:
    """Layer-1 kill-switch: ARCHI_LANG_GUARD=0|false|off|no disables everything unconditionally."""
    src = os.environ if env is None else env
    v = src.get("ARCHI_LANG_GUARD")
    if v is None:
        return False
    return str(v).strip().lower() in ("0", "false", "off", "no")


def is_cvec_kill_switched(env=None) -> bool:
    """Shared R2 kill-switch helper for /metrics reporting."""
    src = os.environ if env is None else env
    for key in ("STRATA_CVEC_ENABLE", "ARCHI_CVEC_ENABLE"):
        v = src.get(key)
        if v is not None and str(v).strip().lower() in ("0", "false", "off", "no"):
            return True
    return False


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
    ):
        self.non_jis_ids = sorted(set(non_jis_ids))
        self.hangul_ids = sorted(set(hangul_ids))
        self.zh_func_ids = sorted(set(zh_func_ids))
        self.think_end_id = int(think_end_id)
        self.fence_ids = sorted(set(fence_ids))
        self.bt1_ids = sorted(set(bt1_ids))
        self.bt2_ids = sorted(set(bt2_ids))
        self.char_to_zh_tokens = char_to_zh_tokens
        self.zh_token_chars = zh_token_chars
        self.char_to_ko_tokens = char_to_ko_tokens
        self.ko_token_chars = ko_token_chars

        self.non_jis_ranges = compress_id_ranges(self.non_jis_ids)
        self.hangul_ranges = compress_id_ranges(self.hangul_ids)
        self.zh_func_ranges = compress_id_ranges(self.zh_func_ids)
        self.fence_ranges = compress_id_ranges(self.fence_ids)
        self.bt1_ranges = compress_id_ranges(self.bt1_ids)
        self.bt2_ranges = compress_id_ranges(self.bt2_ids)

    def counts(self) -> dict:
        return {
            "non_jis_hanzi": len(self.non_jis_ids),
            "hangul": len(self.hangul_ids),
            "zh_func_words": len(self.zh_func_ids),
        }

    def whitelist_ids(self, zh_chars: set, ko_chars: set, include_zh: bool, include_ko: bool,
                      limit: int = MAX_ALLOW_IDS) -> list:
        """Compute token IDs whose non-Japanese characters are all present in the conversation."""
        allow = set()
        if include_zh and zh_chars:
            cand = set()
            for ch in zh_chars:
                tids = self.char_to_zh_tokens.get(ch)
                if tids:
                    cand.update(tids)
            for tid in cand:
                req = self.zh_token_chars.get(tid)
                if req and req.issubset(zh_chars):
                    allow.add(tid)
        if include_ko and ko_chars:
            cand = set()
            for ch in ko_chars:
                tids = self.char_to_ko_tokens.get(ch)
                if tids:
                    cand.update(tids)
            for tid in cand:
                req = self.ko_token_chars.get(tid)
                if req and req.issubset(ko_chars):
                    allow.add(tid)
        if not allow:
            return []
        res = sorted(allow)
        return res[:limit] if len(res) > limit else res


def classify_tokenizer(tok, zh_func_words=DEFAULT_ZH_FUNC_WORDS) -> VocabClassification:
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
            # Incomplete multi-byte UTF-8 fragment: MUST stay protected.
            continue
        if not text:
            continue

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
        if m in ("off", "auto", "ja"):
            return m
    raise ValueError(f"lang_guard mode must be 'off', 'auto', or 'ja', not {val!r}")


class LangGuardConfig:
    """Validated default configuration for Language Guard (defaults strictly OFF)."""

    def __init__(
        self,
        enabled: bool = False,
        mode: str = "off",
        penalty_non_jis: float = -4.5,
        penalty_hangul: float = -4.5,
        penalty_zh_func: float = -3.5,
        exempt_thinking: bool = True,
        exempt_code_block: bool = True,
        whitelist_conversation_chars: bool = True,
        relax_consecutive_hits: int = 3,
        zh_func_words=DEFAULT_ZH_FUNC_WORDS,
    ):
        self.enabled = bool(enabled)
        self.mode = _parse_mode_str(mode) if self.enabled else "off"
        if self.enabled and self.mode == "off":
            self.mode = "auto"
        self.penalty_non_jis = float(penalty_non_jis)
        self.penalty_hangul = float(penalty_hangul)
        self.penalty_zh_func = float(penalty_zh_func)
        self.exempt_thinking = bool(exempt_thinking)
        self.exempt_code_block = bool(exempt_code_block)
        self.whitelist_conversation_chars = bool(whitelist_conversation_chars)
        self.relax_consecutive_hits = max(0, int(relax_consecutive_hits))
        self.zh_func_words = tuple(zh_func_words) if zh_func_words is not None else DEFAULT_ZH_FUNC_WORDS

    @classmethod
    def from_dict(cls, raw, cli_mode=None):
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f'"lang_guard" config must be an object, not {type(raw).__name__}')
        enabled = bool(raw.get("enabled", False))
        mode = raw.get("mode", "auto" if enabled else "off")
        if cli_mode is not None:
            m = _parse_mode_str(cli_mode)
            enabled = (m != "off")
            mode = m
        return cls(
            enabled=enabled,
            mode=mode,
            penalty_non_jis=float(raw.get("penalty_non_jis", -4.5)),
            penalty_hangul=float(raw.get("penalty_hangul", -4.5)),
            penalty_zh_func=float(raw.get("penalty_zh_func", -3.5)),
            exempt_thinking=bool(raw.get("exempt_thinking", True)),
            exempt_code_block=bool(raw.get("exempt_code_block", True)),
            whitelist_conversation_chars=bool(raw.get("whitelist_conversation_chars", True)),
            relax_consecutive_hits=int(raw.get("relax_consecutive_hits", 3)),
            zh_func_words=raw.get("zh_func_words", DEFAULT_ZH_FUNC_WORDS),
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
        self._registered_proc_key = None
        self._registered = False
        self._stats = {
            "requests_guarded": 0,
            "requests_auto_released_zh": 0,
            "requests_auto_released_ko": 0,
            "requests_overridden": 0,
            "cvec_requests_steered": 0,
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

    def _ensure_classified(self) -> VocabClassification:
        with self._mu:
            if self._cls is None:
                self._cls = classify_tokenizer(self._tok, self.cfg.zh_func_words)
            return self._cls

    def warmup(self, engine=None) -> None:
        """Called at startup ONLY when cfg.enabled is True (never when default OFF)."""
        if not self.cfg.enabled or self.kill_switched():
            return
        self._ensure_classified()
        ready = getattr(engine, "ready", None)
        if engine is not None and ready is not None and ready.is_set():
            self.ensure_registered(engine)

    def ensure_registered(self, engine) -> bool:
        """Send BIAS_DEF / BIAS_META once per engine process lifetime (lazy, idempotent)."""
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
        engine.define_bias_group(GROUP_NON_JIS, self.cfg.penalty_non_jis, cls.non_jis_ranges)
        engine.define_bias_group(GROUP_HANGUL, self.cfg.penalty_hangul, cls.hangul_ranges)
        engine.define_bias_group(GROUP_ZH_FUNC, self.cfg.penalty_zh_func, cls.zh_func_ranges)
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

    def resolve_request(self, req, messages, thinking: bool, internal_keepwarm: bool = False, env=None):
        """Return dict of GEN bias_* keys for this request, or None when inactive/bypassed."""
        if internal_keepwarm or self.kill_switched(env):
            return None

        raw_ov, has_ov = _extract_req_override(req)
        mode = self.cfg.mode if self.cfg.enabled else "off"
        exempt_thinking = self.cfg.exempt_thinking
        exempt_code_block = self.cfg.exempt_code_block
        whitelist_chars = self.cfg.whitelist_conversation_chars
        relax_run = self.cfg.relax_consecutive_hits
        pen_non_jis = self.cfg.penalty_non_jis
        pen_hangul = self.cfg.penalty_hangul
        pen_zh_func = self.cfg.penalty_zh_func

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
                if "exempt_code_block" in raw_ov:
                    exempt_code_block = bool(raw_ov["exempt_code_block"])
                if "whitelist_conversation_chars" in raw_ov:
                    whitelist_chars = bool(raw_ov["whitelist_conversation_chars"])
                if "relax_consecutive_hits" in raw_ov:
                    rv = raw_ov["relax_consecutive_hits"]
                    if isinstance(rv, bool) or not isinstance(rv, int) or rv < 0:
                        raise ValueError(f"lang_guard.relax_consecutive_hits must be int >= 0, not {rv!r}")
                    relax_run = rv
                if "penalty_non_jis" in raw_ov:
                    pen_non_jis = float(raw_ov["penalty_non_jis"])
                if "penalty_hangul" in raw_ov:
                    pen_hangul = float(raw_ov["penalty_hangul"])
                if "penalty_zh_func" in raw_ov:
                    pen_zh_func = float(raw_ov["penalty_zh_func"])
            else:
                mode = _parse_mode_str(raw_ov)
            with self._mu:
                self._stats["requests_overridden"] += 1

        if mode == "off":
            return None

        cls = self._ensure_classified()

        # Dynamic multilingual auto-release (mode == "auto" only; mode == "ja" forces Japanese guard)
        release_zh = False
        release_ko = False
        if mode == "auto" and messages:
            last_user_txt = ""
            sys_texts = []
            for m in messages:
                if not isinstance(m, dict):
                    continue
                r = m.get("role")
                if r == "user":
                    last_user_txt = _msg_text(m)
                elif r == "system":
                    sys_texts.append(_msg_text(m))
            probe_txt = last_user_txt + ("\n" + "\n".join(sys_texts) if sys_texts else "")

            zh_cnt = sum(1 for ch in last_user_txt if is_non_jis_hanzi(ch))
            ko_cnt = sum(1 for ch in last_user_txt if is_hangul(ch))
            if zh_cnt >= 2 or _ZH_EXPLICIT_RE.search(probe_txt):
                release_zh = True
            if ko_cnt >= 2 or _KO_EXPLICIT_RE.search(probe_txt):
                release_ko = True

            if release_zh or release_ko:
                with self._mu:
                    if release_zh:
                        self._stats["requests_auto_released_zh"] += 1
                    if release_ko:
                        self._stats["requests_auto_released_ko"] += 1

        def _fmt_grp(name: str, pen: float, default_pen: float) -> str:
            if pen != default_pen:
                return f"{name}:{pen:g}"
            return name

        groups = []
        include_zh = not release_zh
        include_ko = not release_ko
        if include_zh and cls.non_jis_ids:
            groups.append(_fmt_grp(GROUP_NON_JIS, pen_non_jis, self.cfg.penalty_non_jis))
        if include_ko and cls.hangul_ids:
            groups.append(_fmt_grp(GROUP_HANGUL, pen_hangul, self.cfg.penalty_hangul))
        if include_zh and cls.zh_func_ids:
            groups.append(_fmt_grp(GROUP_ZH_FUNC, pen_zh_func, self.cfg.penalty_zh_func))

        if not groups:
            return None

        # Conversation character whitelist (protect quoted Hanzi / Hangul from system/user/tool turns)
        allow_ranges = ""
        if whitelist_chars and messages:
            conv_zh = set()
            conv_ko = set()
            for m in messages:
                if not isinstance(m, dict):
                    continue
                if m.get("role") in ("system", "user", "tool"):
                    t = _msg_text(m)
                    for ch in t:
                        if include_zh and is_non_jis_hanzi(ch):
                            conv_zh.add(ch)
                        elif include_ko and is_hangul(ch):
                            conv_ko.add(ch)
            if conv_zh or conv_ko:
                allow_ids = cls.whitelist_ids(conv_zh, conv_ko, include_zh, include_ko)
                if allow_ids:
                    allow_ranges = compress_id_ranges(allow_ids)

        with self._mu:
            self._stats["requests_guarded"] += 1

        plan = {
            "bias_groups": ",".join(groups),
            "bias_phase": "after_think" if (thinking and exempt_thinking) else "always",
            "bias_code_exempt": bool(exempt_code_block),
            "bias_relax_run": int(relax_run),
        }
        if allow_ranges and allow_ranges != "-":
            plan["bias_allow"] = allow_ranges
        return plan

    def metrics(self, engine_info=None, env=None) -> dict:
        """Build the unified /metrics v2 `runtime_control` section (R3 + Phase 27 R2 schema)."""
        info = engine_info if isinstance(engine_info, dict) else {}
        ks = self.kill_switched(env)
        cvec_ks = self.cvec_kill_switched(env)
        with self._mu:
            counts = self._cls.counts() if self._cls is not None else {
                "non_jis_hanzi": 0, "hangul": 0, "zh_func_words": 0,
            }
            reg = bool(self._registered)
            st = dict(self._stats)
        return {
            "lang_guard": {
                "enabled": bool(self.cfg.enabled and not ks),
                "kill_switch": ks,
                "mode": "off" if ks else self.cfg.mode,
                "registered": reg,
                "vocab_counts": counts,
                "requests_guarded": st["requests_guarded"],
                "requests_auto_released_zh": st["requests_auto_released_zh"],
                "requests_auto_released_ko": st["requests_auto_released_ko"],
                "requests_overridden": st["requests_overridden"],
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
