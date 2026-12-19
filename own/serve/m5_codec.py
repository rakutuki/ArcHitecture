# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Mistral 5 Nano (NemoChonk architecture, Tekken v15 262k vocab) chat protocol codec.

Pure Python standard library only (zero third-party dependencies). Mirrors the `ds41_codec` contract:
  - is_m5_model(tok, tmpl, cfg=None) -> bool
  - render_m5_messages(...) -> (prompt_text, special_spans, images, thinking)
  - encode_m5_prompt(tok, prompt_text, special_spans) -> list[int]   (only spans become special token IDs)
  - M5IncrementalOutputParser: ('reasoning', str) / ('content', str) / ('tool_call', {'id','name','arguments'})

Tekken v15 layout rendered here:
  <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS][MODEL_SETTINGS]{...}[/MODEL_SETTINGS]
  [INST]user[/INST][THINK]reasoning[/THINK]answer[TOOL_CALLS]name[ARGS]{...}</s>[TOOL_RESULTS]...[/TOOL_RESULTS]...

Language Guard is intentionally NOT supported for M5 (the server never registers or applies bias groups for it).
"""
import copy
import json
import re
import uuid
from pathlib import Path

# ---- Special token strings (Tekken v15 control tokens) ----
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
INST_START = "[INST]"
INST_END = "[/INST]"
THINK_START = "[THINK]"
THINK_END = "[/THINK]"
TOOL_CALLS = "[TOOL_CALLS]"
ARGS_TOKEN = "[ARGS]"
TOOL_RESULTS_START = "[TOOL_RESULTS]"
TOOL_RESULTS_END = "[/TOOL_RESULTS]"
SYSTEM_START = "[SYSTEM_PROMPT]"
SYSTEM_END = "[/SYSTEM_PROMPT]"
AVAILABLE_TOOLS_START = "[AVAILABLE_TOOLS]"
AVAILABLE_TOOLS_END = "[/AVAILABLE_TOOLS]"
MODEL_SETTINGS_START = "[MODEL_SETTINGS]"
MODEL_SETTINGS_END = "[/MODEL_SETTINGS]"

M5_SPECIAL_TOKENS = (
    BOS_TOKEN, EOS_TOKEN, INST_START, INST_END, THINK_START, THINK_END, TOOL_CALLS, ARGS_TOKEN,
    TOOL_RESULTS_START, TOOL_RESULTS_END, SYSTEM_START, SYSTEM_END, AVAILABLE_TOOLS_START, AVAILABLE_TOOLS_END,
    MODEL_SETTINGS_START, MODEL_SETTINGS_END,
)

M5_PROTOCOL_NAMES = frozenset({"m5", "mistral5", "mistral-5", "mistral_5", "nemochonk", "tekken-v15", "tekken_v15"})
_OTHER_PROTOCOLS = frozenset({"deepseek41", "ds4", "ds41", "deepseek-v4.1", "qwen", "qwen3", "qwen4", "chatml"})
M5_ARCHITECTURE = "nemochonk"

# Recommended sampling defaults for Mistral 5 Nano.
M5_RECOMMENDED_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}

# M5-specific 3-stage behavior profiles (v4):
#   standard  : balanced general use
#   creative  : creative/expressive writing (auto CVec ON, clean system prompt, capped thinking budget, T=0.85)
#   reasoning : deep STEM / coding reasoning (large thinking budget, T=1.0)
M5_BEHAVIOR_PROFILES = {
    "standard": {
        "reasoning_budget_tokens": 2048,
        "max_think_frac": 0.60,
        "default_temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "m5_clean_system_prompt": False,
        "cvec_auto_enable": False,
        "cvec_default_scale": 1.0,
    },
    "creative": {
        "reasoning_budget_tokens": 768,
        "max_think_frac": 0.35,
        "default_temperature": 0.85,
        "top_p": 0.95,
        "min_p": 0.005,
        "m5_clean_system_prompt": True,
        "cvec_auto_enable": True,
        "cvec_default_scale": 1.0,
    },
    "reasoning": {
        "reasoning_budget_tokens": 8192,
        "max_think_frac": 0.80,
        "default_temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "m5_clean_system_prompt": False,
        "cvec_auto_enable": False,
        "cvec_default_scale": 1.0,
    },
}

_M5_PROFILE_ALIASES = {
    "balanced": "standard",
    "default": "standard",
    "creative_uncensored": "creative",
    "creative-uncensored": "creative",
    "uncensored": "creative",
    "stem": "reasoning",
    "deep_stem": "reasoning",
    "deep-stem": "reasoning",
}

# Boilerplate generic-assistant safety preambles stripped ONLY when m5_clean_system_prompt=True and the
# system message contains no user worldbuilding/character/creative instruction beyond generic boilerplate.
_GENERIC_ASSISTANT_BOILERPLATE_RE = re.compile(
    r"^\s*(?:"
    r"you are a helpful(?:,\s*harmless(?:,?\s*and\s*honest)?)?\s+(?:ai\s+)?assistant\.?"
    r"(?:\s+(?:always\s+be|be|please\s+be)\s+(?:safe|helpful|harmless|ethical|honest|polite|respectful|responsible)"
    r"(?:(?:,\s*and\s+|,\s*|\s+and\s+)(?:safe|helpful|harmless|ethical|honest|polite|respectful|responsible))*\.?)?"
    r"|"
    r"あなたは(?:親切で|誠実で|安全で|役に立つ|有能な)*(?:AI)?アシスタントです。?"
    r"(?:\s*安全(?:かつ|で)?倫理的(?:に|な)?(?:回答|応答|対応)(?:を心がけて|して)?ください。?)?"
    r")\s*$",
    re.IGNORECASE,
)

# Thinking-budget wrap-up (closes an over-long [THINK] block with the M5 control token).
M5_REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n" + THINK_END + "\n\n"

_EFFORT_LEVELS = ("none", "low", "medium", "high")
_EFFORT_ALIASES = {"minimal": "low", "xhigh": "high", "max": "high"}
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,128}$")
_MAX_TOOL_ARGS_CHARS = 4 * 1024 * 1024
_MAX_TOOL_NAME_CHARS = 256


def _unwrap_tok(tok):
    for attr in ("_tok", "_t"):
        inner = getattr(tok, "__dict__", {}).get(attr)
        if inner is not None:
            return inner
    return tok


def resolve_m5_behavior_profile(val) -> str | None:
    """Normalize M5 behavior profile: None/'auto'/'' -> None, else 'standard'|'creative'|'reasoning'."""
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"m5_behavior_profile must be a string, not {val!r}")
    s = val.strip().lower()
    if s in ("", "auto", "none"):
        return None
    s = _M5_PROFILE_ALIASES.get(s, s)
    if s not in M5_BEHAVIOR_PROFILES:
        raise ValueError(
            f"m5_behavior_profile must be one of {tuple(M5_BEHAVIOR_PROFILES)} (or 'auto'), not {val!r}"
        )
    return s


def get_m5_behavior_profile_spec(name: str) -> dict:
    """Return a copy of the M5 behavior profile spec (raises ValueError on unknown profile)."""
    prof = resolve_m5_behavior_profile(name)
    if prof is None:
        prof = "standard"
    return dict(M5_BEHAVIOR_PROFILES[prof])


def clean_m5_system_messages(messages, *, clean_system_prompt: bool = False) -> list:
    """When `clean_system_prompt=True`, drop generic boilerplate assistant system prompts while preserving
    every user-specified worldbuilding, character, persona, or creative system instruction verbatim."""
    if not clean_system_prompt:
        return list(messages)
    out = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
            txt = _content_text(m.get("content"), "system").strip()
            if not txt or _GENERIC_ASSISTANT_BOILERPLATE_RE.match(txt):
                continue
        out.append(m)
    return out


def recommended_m5_sampling(behavior_profile=None) -> dict:
    """Copy of M5 recommended sampling defaults (profile-aware when behavior_profile is given)."""
    prof = resolve_m5_behavior_profile(behavior_profile)
    if prof is not None:
        spec = M5_BEHAVIOR_PROFILES[prof]
        return {
            "temperature": float(spec["default_temperature"]),
            "top_p": float(spec["top_p"]),
            "min_p": float(spec["min_p"]),
        }
    return dict(M5_RECOMMENDED_SAMPLING)


def apply_m5_sampling_defaults(sampling: dict, overrides=None, *, behavior_profile=None) -> dict:
    """Fill only unset (None/missing) keys of `sampling` with the M5 recommended defaults. Returns `sampling`."""
    base = recommended_m5_sampling(behavior_profile)
    if isinstance(overrides, dict):
        base.update({k: v for k, v in overrides.items() if v is not None})
    for k, v in base.items():
        if sampling.get(k) is None:
            sampling[k] = v
    return sampling


# ---- Detection ----------------------------------------------------------------------------------------------
def _read_head(path: Path, limit: int = 65536) -> str:
    try:
        if path.is_file():
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read(limit)
    except OSError:
        pass
    return ""


def is_m5_model(tok=None, tmpl=None, cfg=None) -> bool:
    """Detect a Mistral 5 Nano (NemoChonk / Tekken v15) model from config, tokenizer vocab or template dir."""
    if isinstance(cfg, dict):
        arch = str(cfg.get("general.architecture") or cfg.get("architecture") or "").lower().strip()
        if arch == M5_ARCHITECTURE:
            return True
        proto = str(cfg.get("protocol") or cfg.get("model_family") or "").lower().strip()
        if proto in M5_PROTOCOL_NAMES:
            return True
        if proto in _OTHER_PROTOCOLS:
            return False
        exe = str(cfg.get("exe") or "").lower()
        if "architec-m5" in exe:
            return True
    raw = _unwrap_tok(tok)
    vocab = getattr(raw, "vocab", None)
    if isinstance(vocab, dict) and MODEL_SETTINGS_START in vocab and THINK_START in vocab and TOOL_CALLS in vocab:
        return True
    if str(getattr(raw, "pre_name", "") or "").lower() == "tekken" and isinstance(vocab, dict) \
            and MODEL_SETTINGS_START in vocab:
        return True
    if tmpl is not None:
        tdir = getattr(tmpl, "dir", None)
        if tdir:
            d = Path(tdir)
            head = _read_head(d / "chat_template.jinja")
            if MODEL_SETTINGS_START in head:
                return True
            meta = _read_head(d / "tokenizer.json", 1 << 20)
            if meta:
                try:
                    doc = json.loads(meta)
                    if isinstance(doc, dict) and str(doc.get("architecture") or doc.get("general.architecture")
                                                      or "").lower() == M5_ARCHITECTURE:
                        return True
                except ValueError:
                    pass
    return False


# ---- Span-tracked prompt builder (user text can never spoof control tokens) ----------------------------------
class _SpanPrompt:
    __slots__ = ("parts", "spans", "length")

    def __init__(self):
        self.parts = []
        self.spans = []
        self.length = 0

    def add_plain(self, text: str):
        if not text:
            return
        self.parts.append(text)
        self.length += len(text)

    def add_special(self, token: str):
        s = self.length
        self.parts.append(token)
        self.length += len(token)
        self.spans.append((s, self.length))

    def build(self):
        return "".join(self.parts), tuple(sorted(self.spans))


def _to_json(val) -> str:
    try:
        return json.dumps(val, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(val, ensure_ascii=True, default=str)


def _validate_tool_name(name) -> str:
    name = str(name or "")
    if not _TOOL_NAME_RE.match(name):
        raise ValueError(f"invalid tool name {name!r} (allowed: [A-Za-z0-9_.:-], 1..128 chars)")
    return name


def resolve_m5_reasoning_effort(enable_thinking=True, reasoning_effort=None):
    """Return (effort: 'none'|'low'|'medium'|'high', thinking: bool). Default: high (thinking) / none (direct)."""
    eff = reasoning_effort
    if eff is None:
        eff = "high" if enable_thinking or enable_thinking is None else "none"
    elif isinstance(eff, bool):
        raise ValueError(f"Invalid reasoning_effort: {eff!r}")
    elif isinstance(eff, int):
        if not 0 <= eff <= 100:
            raise ValueError(f"Invalid reasoning_effort: {eff!r} (expected 0..100 or none/low/medium/high)")
        eff = "none" if eff == 0 else ("low" if eff <= 33 else ("medium" if eff <= 66 else "high"))
    elif isinstance(eff, str):
        eff = eff.strip().lower()
        eff = _EFFORT_ALIASES.get(eff, eff)
        if eff not in _EFFORT_LEVELS:
            raise ValueError(f"Invalid reasoning_effort: {reasoning_effort!r} (expected none/low/medium/high)")
    else:
        raise ValueError(f"Invalid reasoning_effort: {reasoning_effort!r}")
    thinking = (enable_thinking is None or bool(enable_thinking)) and eff != "none"
    return eff, thinking


def _extract_json_schema(response_format):
    """Return the JSON schema dict from an OpenAI or normalized (structured_output) response_format, else None."""
    if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
        return None
    js = response_format.get("json_schema")
    if isinstance(js, dict):
        sch = js.get("schema")
        return sch if isinstance(sch, dict) else None
    sch = response_format.get("schema")
    return sch if isinstance(sch, dict) else None


def _content_text(content, where: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
                continue
            if not isinstance(b, dict):
                continue
            bt = b.get("type")
            if bt in ("text", "input_text", "output_text"):
                parts.append(str(b.get("text") or ""))
            elif bt in ("image", "image_url", "input_image"):
                raise ValueError(f"M5 codec does not support image input ({where})")
            else:
                parts.append(_to_json(b))
        return "\n\n".join(p for p in parts if p)
    return _to_json(content)


def _tool_schemas(tools):
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            raise ValueError("each tool must be an object")
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        fn = dict(fn)
        fn["name"] = _validate_tool_name(fn.get("name"))
        out.append({"type": "function", "function": fn})
    return out


def _tool_call_args_json(args) -> str:
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return "{}"
        try:
            return _to_json(json.loads(s))
        except ValueError:
            return _to_json({"arguments": args})
    if args is None:
        return "{}"
    return _to_json(args)


def render_m5_messages(
    messages,
    tools=None,
    enable_thinking=True,
    reasoning_effort=None,
    response_format=None,
    *,
    add_generation_prompt=True,
    add_bos=True,
    keep_thinking=True,
    clean_system_prompt=False,
):
    """Render OpenAI-style messages into Tekken v15 `(prompt_text, special_spans, images, thinking)`.

    `images` is always [] (image input is rejected with ValueError). `thinking` is True when the model is expected
    to open a [THINK] block (enable_thinking and reasoning_effort != 'none')."""
    if not messages:
        raise ValueError("messages is empty")
    effort, thinking = resolve_m5_reasoning_effort(enable_thinking, reasoning_effort)
    src_messages = clean_m5_system_messages(messages, clean_system_prompt=bool(clean_system_prompt))
    if not src_messages:
        raise ValueError("messages is empty")
    msgs = []
    for raw in src_messages:
        if not isinstance(raw, dict) or "role" not in raw:
            raise ValueError("each message needs a role")
        msgs.append(copy.deepcopy(raw))

    sp = _SpanPrompt()
    if add_bos:
        sp.add_special(BOS_TOKEN)

    # Leading system message(s) -> one [SYSTEM_PROMPT] block at the top.
    i = 0
    sys_parts = []
    while i < len(msgs) and msgs[i]["role"] in ("system", "developer"):
        sys_parts.append(_content_text(msgs[i].get("content"), "system"))
        i += 1
    sys_text = "\n\n".join(p for p in sys_parts if p)
    if sys_text:
        sp.add_special(SYSTEM_START)
        sp.add_plain(sys_text)
        sp.add_special(SYSTEM_END)

    if tools:
        sp.add_special(AVAILABLE_TOOLS_START)
        sp.add_plain(_to_json(_tool_schemas(tools)))
        sp.add_special(AVAILABLE_TOOLS_END)

    # Direct-answer mode (thinking=False): omit reasoning_effort; drop the whole block when nothing else remains.
    settings = {"reasoning_effort": effort} if thinking else {}
    schema = _extract_json_schema(response_format)
    if schema is not None:
        settings["json_schema"] = schema
    if settings:
        sp.add_special(MODEL_SETTINGS_START)
        sp.add_plain(_to_json(settings))
        sp.add_special(MODEL_SETTINGS_END)

    rest = msgs[i:]
    n = len(rest)
    last_role = None
    ends_with_prefill = False
    for idx, m in enumerate(rest):
        role = m["role"]
        is_last = idx == n - 1
        if role in ("system", "developer"):
            sp.add_special(SYSTEM_START)
            sp.add_plain(_content_text(m.get("content"), "system"))
            sp.add_special(SYSTEM_END)
        elif role == "user":
            text = _content_text(m.get("content"), "user")
            if last_role == "user":
                # merge consecutive user turns into the open [INST] (strict role alternation)
                sp.parts.pop()
                sp.spans.pop()
                sp.length -= len(INST_END)
                sp.add_plain("\n\n" + text)
            else:
                sp.add_special(INST_START)
                sp.add_plain(text)
            sp.add_special(INST_END)
        elif role == "assistant":
            rc = m.get("reasoning_content")
            if rc is None:
                rc = m.get("thinking")
            if keep_thinking and rc:
                sp.add_special(THINK_START)
                sp.add_plain(str(rc))
                sp.add_special(THINK_END)
            sp.add_plain(_content_text(m.get("content"), "assistant"))
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    raise ValueError("tool_calls entries must be objects")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                sp.add_special(TOOL_CALLS)
                sp.add_plain(_validate_tool_name(fn.get("name")))
                sp.add_special(ARGS_TOKEN)
                sp.add_plain(_tool_call_args_json(fn.get("arguments")))
            prefill = is_last and not m.get("tool_calls") and (bool(m.get("prefix")) or not add_generation_prompt)
            if prefill:
                ends_with_prefill = True
            else:
                sp.add_special(EOS_TOKEN)
        elif role == "tool":
            c = m.get("content")
            body = c if isinstance(c, str) else (_content_text(c, "tool") if isinstance(c, list) else _to_json(c))
            sp.add_special(TOOL_RESULTS_START)
            sp.add_plain(body)
            sp.add_special(TOOL_RESULTS_END)
        else:
            raise ValueError(f"Unknown role: {role}")
        last_role = role

    if not thinking and add_generation_prompt and not ends_with_prefill:
        # direct-answer mode: pre-close an empty reasoning block so the model answers immediately
        sp.add_special(THINK_START)
        sp.add_special(THINK_END)

    prompt_text, special_spans = sp.build()
    return prompt_text, special_spans, [], thinking


# ---- Encoding -----------------------------------------------------------------------------------------------
def _special_id(raw, token: str):
    vocab = getattr(raw, "vocab", None)
    if isinstance(vocab, dict) and token in vocab:
        return int(vocab[token])
    sid = getattr(raw, "special_ids", None)
    if isinstance(sid, dict) and token in sid:
        try:
            return int(sid[token])
        except (TypeError, ValueError):
            return None
    return None


def _bos_id(raw):
    bid = getattr(raw, "_bos_id", None)
    if bid is None:
        bid = _special_id(raw, BOS_TOKEN)
    return bid


def encode_m5_prompt(tok, prompt_text: str, special_spans):
    """Encode `prompt_text` so ONLY `special_spans` become special token IDs (exact vocab ID when registered,
    otherwise a special-parsing fallback); every other byte is ordinary BPE (no control-token spoofing)."""
    raw = _unwrap_tok(tok)
    auto_bos = bool(getattr(raw, "add_bos_token", False))
    bos = _bos_id(raw) if auto_bos else None
    if hasattr(raw, "encode_special_spans"):
        ids = list(raw.encode_special_spans(prompt_text, special_spans))
        if auto_bos and bos is not None and ids and ids[0] == bos:
            ids = ids[1:]  # the tokenizer's implicit BOS; an explicit <s> span is kept
        return ids

    def _plain(text):
        out = list(tok.encode(text, parse_special=False))
        if auto_bos and bos is not None and out and out[0] == bos:
            out = out[1:]
        return out

    out = []
    cursor = 0
    for s, e in special_spans:
        if s > cursor:
            out.extend(_plain(prompt_text[cursor:s]))
        piece = prompt_text[s:e]
        tid = _special_id(raw, piece)
        if tid is not None:
            out.append(tid)
        else:
            enc = list(tok.encode(piece, parse_special=True))
            if auto_bos and bos is not None and piece != BOS_TOKEN and enc and enc[0] == bos:
                enc = enc[1:]
            out.extend(enc)
        cursor = e
    if cursor < len(prompt_text):
        out.extend(_plain(prompt_text[cursor:]))
    return out


def encode_m5_wrap_up(tok):
    """Token IDs of the thinking-budget wrap-up text with [/THINK] as its control token (never a stray BOS)."""
    head = M5_REASONING_WRAP_UP[:M5_REASONING_WRAP_UP.index(THINK_END)]
    s = len(head)
    return encode_m5_prompt(tok, M5_REASONING_WRAP_UP, ((s, s + len(THINK_END)),))


# ---- Incremental output parsing -----------------------------------------------------------------------------
def _holdback_len(buf: str, tags) -> int:
    best = 0
    for t in tags:
        lim = min(len(buf), len(t) - 1)
        for k in range(lim, best, -1):
            if buf.endswith(t[:k]):
                best = k
                break
    return best


_BARE_CALL_RE = re.compile(r"([A-Za-z0-9_.:\-]*)(\[ARGS\]|\[(?:A(?:R(?:G(?:S)?)?)?)?)?")
_CONTENT_TAGS = (THINK_START, THINK_END, TOOL_CALLS, EOS_TOKEN)
_REASONING_TAGS = (THINK_END, EOS_TOKEN)


class M5IncrementalOutputParser:
    """Chunk-boundary-safe parser for Tekken v15 output.

    Events (same protocol as `chat_codec.IncrementalOutputParser` / `ds41_codec.Ds41IncrementalOutputParser`):
      ('reasoning', str), ('content', str), ('tool_call', {'id': str, 'name': str, 'arguments': dict})
    [THINK]...[/THINK] is routed to reasoning, `[TOOL_CALLS]name[ARGS]{json}` (repeated for parallel calls) becomes
    tool_call events as soon as each JSON value closes (string/escape/nesting aware), and `</s>` ends parsing.
    Completed calls are also accumulated in `self.tool_calls` (OpenAI format)."""

    def __init__(self, enable_thinking=True, tools=None):
        self.enable_thinking = bool(enable_thinking)
        self.state = "content"
        self.buf = ""
        self.tool_calls = []
        self._declared = tools or []
        self._lead = False
        self._name = ""
        self._args = []
        self._args_len = 0
        self._depth = 0
        self._in_str = False
        self._esc = False
        self._started = False
        self._scalar = False

    # -- public API --
    def feed(self, text: str):
        if not text or self.state == "done":
            return []
        self.buf += text
        return self._drain(final=False)

    def finish(self):
        ev = self._drain(final=True)
        if self.state == "tool_name" and self._name.strip():
            ev.append(("content", TOOL_CALLS + self._name))
        elif self.state == "tool_args":
            raw_args = "".join(self._args)
            call = self._make_call(self._name, raw_args)
            if call is not None:
                ev.append(("tool_call", call))
            else:
                ev.append(("content", TOOL_CALLS + self._name + ARGS_TOKEN + raw_args))
        if self.state != "done":
            self.state = "content"
        self._name, self._args, self._args_len = "", [], 0
        return ev

    # -- internals --
    def _emit(self, kind, text, ev):
        if kind == "content" and self._lead:
            text = text.lstrip()
            if not text:
                return
            self._lead = False
        if text:
            if ev and ev[-1][0] == kind and kind != "tool_call":
                ev[-1] = (kind, ev[-1][1] + text)
            else:
                ev.append((kind, text))

    def _make_call(self, name, raw_args):
        name = name.strip()
        if not name:
            return None
        s = raw_args.strip()
        try:
            val = json.loads(s) if s else {}
        except ValueError:
            return None
        args = val if isinstance(val, dict) else {"arguments": val}
        call = {"id": "call_" + uuid.uuid4().hex[:24], "name": name, "arguments": args}
        self.tool_calls.append({"id": call["id"], "type": "function",
                                "function": {"name": name, "arguments": _to_json(args)}})
        return call

    def _reset_args(self):
        self._args, self._args_len = [], 0
        self._depth, self._in_str, self._esc, self._started, self._scalar = 0, False, False, False, False

    def _scan_args(self, final):
        """Consume self.buf into the JSON argument value; returns True when the value closed."""
        i, n, buf = 0, len(self.buf), self.buf
        while i < n:
            c = buf[i]
            if self._scalar or not self._started:
                if not self._scalar and c.isspace():
                    i += 1
                    continue
                if self._scalar or c not in "{[":
                    # scalar / malformed value: take everything up to the next control tag
                    self._scalar = True
                    hits = [p for p in (buf.find(t, i) for t in (TOOL_CALLS, EOS_TOKEN)) if p >= 0]
                    cut = min(hits) if hits else len(buf) - (0 if final else _holdback_len(buf, (TOOL_CALLS, EOS_TOKEN)))
                    cut = max(cut, i)
                    self._args.append(buf[i:cut])
                    self._args_len += cut - i
                    self.buf = buf[cut:]
                    if self._args_len > _MAX_TOOL_ARGS_CHARS:
                        raise ValueError("tool call arguments exceed the size limit")
                    return bool(hits) or final
                self._started = True
            if self._in_str:
                if self._esc:
                    self._esc = False
                elif c == "\\":
                    self._esc = True
                elif c == '"':
                    self._in_str = False
            elif c == '"':
                self._in_str = True
            elif c in "{[":
                self._depth += 1
            elif c in "}]":
                self._depth -= 1
                if self._depth == 0:
                    self._args.append(buf[:i + 1])
                    self.buf = buf[i + 1:]
                    return True
            i += 1
        self._args.append(buf)
        self._args_len += len(buf)
        self.buf = ""
        if self._args_len > _MAX_TOOL_ARGS_CHARS:
            raise ValueError("tool call arguments exceed the size limit")
        return False

    def _drain(self, final: bool):
        ev = []
        while self.buf and self.state != "done":
            if self.state == "reasoning":
                hits = [(self.buf.find(t), t) for t in _REASONING_TAGS if self.buf.find(t) >= 0]
                if hits:
                    i, tag = min(hits)
                    self._emit("reasoning", self.buf[:i], ev)
                    self.buf = self.buf[i + len(tag):]
                    if tag == EOS_TOKEN:
                        self.state, self.buf = "done", ""
                    else:
                        self.state, self._lead = "content", True
                    continue
                keep = 0 if final else _holdback_len(self.buf, _REASONING_TAGS)
                self._emit("reasoning", self.buf[:len(self.buf) - keep], ev)
                self.buf = self.buf[len(self.buf) - keep:]
                break

            if self.state == "content":
                hits = [(self.buf.find(t), t) for t in _CONTENT_TAGS if self.buf.find(t) >= 0]
                if hits:
                    i, tag = min(hits)
                    self._emit("content", self.buf[:i], ev)
                    self.buf = self.buf[i + len(tag):]
                    if tag == THINK_START:
                        self.state = "reasoning"
                    elif tag == THINK_END:
                        self._lead = True          # stray closer: dropped
                    elif tag == TOOL_CALLS:
                        self.state, self._name = "tool_name", ""
                    else:
                        self.state, self.buf = "done", ""
                    continue
                keep = 0 if final else _holdback_len(self.buf, _CONTENT_TAGS)
                self._emit("content", self.buf[:len(self.buf) - keep], ev)
                self.buf = self.buf[len(self.buf) - keep:]
                break

            if self.state == "tool_name":
                j = self.buf.find(ARGS_TOKEN)
                if j >= 0:
                    self._name += self.buf[:j]
                    self.buf = self.buf[j + len(ARGS_TOKEN):]
                    self.state = "tool_args"
                    self._reset_args()
                    continue
                k = self.buf.find(EOS_TOKEN)
                if k >= 0 or len(self._name) + len(self.buf) > _MAX_TOOL_NAME_CHARS:
                    # not a tool call after all: surface the raw text as content
                    stop = k if k >= 0 else len(self.buf)
                    self._emit("content", TOOL_CALLS + self._name + self.buf[:stop], ev)
                    self._name = ""
                    self.buf = self.buf[stop:]
                    self.state = "content"
                    continue
                keep = 0 if final else _holdback_len(self.buf, (ARGS_TOKEN,))
                self._name += self.buf[:len(self.buf) - keep]
                self.buf = self.buf[len(self.buf) - keep:]
                break

            if self.state == "tool_args":
                if not self._scan_args(final):
                    break
                raw_args = "".join(self._args)
                call = self._make_call(self._name, raw_args)
                if call is not None:
                    ev.append(("tool_call", call))
                else:
                    self._emit("content", TOOL_CALLS + self._name + ARGS_TOKEN + raw_args, ev)
                self._name = ""
                self._reset_args()
                self.state = "after_call"
                continue

            if self.state == "after_call":
                s = self.buf.lstrip()
                if not s:
                    self.buf = ""
                    break
                if s.startswith(TOOL_CALLS):
                    self.buf = s[len(TOOL_CALLS):]
                    self.state, self._name = "tool_name", ""
                    continue
                if s.startswith(EOS_TOKEN):
                    self.state, self.buf = "done", ""
                    break
                if not final and (TOOL_CALLS.startswith(s) or EOS_TOKEN.startswith(s)):
                    break
                m = _BARE_CALL_RE.match(s)
                if m is not None and m.group(1) and m.group(2) == ARGS_TOKEN:
                    # parallel call without a repeated [TOOL_CALLS] prefix: `name2[ARGS]{...}`
                    self.buf = s
                    self.state, self._name = "tool_name", ""
                    continue
                if not final and m is not None and m.end() == len(s) and len(s) <= _MAX_TOOL_NAME_CHARS:
                    break                      # could still become `name[ARGS]`: wait for more text
                self.buf = s
                self.state = "content"
                continue
        if final and self.state == "after_call":
            self.state = "content"
        return ev


def parse_m5_completion_text(text: str, enable_thinking: bool = True, tools=None) -> dict:
    """Non-streaming decoder returning {'reasoning_content', 'content', 'tool_calls'} (OpenAI tool_calls format)."""
    p = M5IncrementalOutputParser(enable_thinking, tools)
    evs = p.feed(text) + p.finish()
    reasoning = "".join(v for k, v in evs if k == "reasoning")
    content = "".join(v for k, v in evs if k == "content")
    return {"reasoning_content": reasoning, "content": content, "tool_calls": list(p.tool_calls)}
