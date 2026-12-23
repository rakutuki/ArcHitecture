# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""chat_codec: tokenizer abstraction, chat-template rendering, OpenAI request shaping, incremental output parser."""
import json
import os
import re
import sys
import threading
import time
import uuid
from array import array
from collections import OrderedDict
from pathlib import Path

VISION_START, IMAGE_PAD, VISION_END = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
IM_START, IM_END, EOT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
IMAGE_PLACEHOLDER = VISION_START + IMAGE_PAD + VISION_END
SPECIALS = [IM_START, IM_END, EOT, VISION_START, IMAGE_PAD, VISION_END, "<think>", "</think>", "<tool_call>", "</tool_call>"]


class ByteTokenizer:
    """Fallback: UTF-8 bytes are ids 0..255, special tokens are 256+."""
    is_fallback = True

    def __init__(self):
        self.special_ids = {s: 256 + i for i, s in enumerate(SPECIALS)}
        self.id_special = {v: k for k, v in self.special_ids.items()}
        self._re = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")
        self.eos_ids = [self.special_ids[IM_END], self.special_ids[EOT]]

    def encode(self, text, parse_special=True):
        out = []
        for part in (self._re.split(text) if parse_special else [text]):
            if parse_special and part in self.special_ids:
                out.append(self.special_ids[part])
            else:
                out.extend(part.encode("utf-8"))
        return out

    def encode_plain_spans(self, text, plain_spans):
        if not plain_spans:
            return self.encode(text, parse_special=True)
        out, pos = [], 0
        for m in self._re.finditer(text):
            s, e = m.start(), m.end()
            if any(ps <= s and e <= pe for ps, pe in plain_spans):
                continue
            if s > pos:
                out.extend(text[pos:s].encode("utf-8"))
            out.append(self.special_ids[m.group(0)])
            pos = e
        if pos < len(text):
            out.extend(text[pos:].encode("utf-8"))
        return out

    def decode(self, ids):
        buf, out = bytearray(), []
        for i in ids:
            if i < 256:
                buf.append(i)
            else:
                out.append(bytes(buf).decode("utf-8", "replace"))
                buf = bytearray()
                out.append(self.id_special.get(i, ""))
        out.append(bytes(buf).decode("utf-8", "replace"))
        return "".join(out)


class _LegacyTok:
    """Thin adapter over the optional external tokenizer module `Tokenizer` (API probed defensively)."""
    is_fallback = False

    def __init__(self, tok):
        self.tok = tok
        special = getattr(tok, "special_ids", None) or {}
        ids = {int(v) for k, v in special.items()
               if k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id")}
        ids.update(int(v) for v in (getattr(tok, "eos_ids", None) or []))
        for text in (IM_END, EOT, "<|return|>", "<|call|>"):
            try:
                one = self.encode(text, parse_special=True)
            except (KeyError, ValueError):
                continue
            if len(one) == 1:
                ids.add(one[0])
        self.eos_ids = sorted(ids or {248044, 248046})

    def encode(self, text, parse_special=True):
        try:
            return list(self.tok.encode(text, parse_special=parse_special))
        except TypeError:
            return list(self.tok.encode(text))

    def decode(self, ids):
        return self.tok.decode(list(ids))


_StrataTok = _LegacyTok  # hidden compat alias


def load_tokenizer(tokenizer_dir, search_roots=()):
    """Optional legacy tokenizer module when vocab.json + module are available, else ByteTokenizer."""
    try:
        tp = Path(tokenizer_dir) if tokenizer_dir else None
        if tp and (tp / "vocab.json").exists():
            try:
                from .bpe_tokenizer import BpeTokenizer
                return BpeTokenizer.from_dir(tp)
            except Exception:
                pass  # fall through to the legacy loader
            try:
                import strata_tokenizer as st
            except ImportError:
                st = None
                for root in search_roots:
                    cand = Path(root) / "tools"
                    if (cand / "strata_tokenizer.py").exists():
                        sys.path.insert(0, str(cand))
                        import strata_tokenizer as st
                        break
            if st is not None:
                return _LegacyTok(st.Tokenizer.from_dir(str(tp)))
    except Exception:
        pass
    print("[own-serve] WARNING: fell back to ByteTokenizer (tokenizer_dir=%r); token ids will NOT match the engine vocabulary"
          % (str(tokenizer_dir) if tokenizer_dir else None), file=sys.stderr, flush=True)
    return ByteTokenizer()


def normalize_tools(tools):
    """Recursively key-sort every dict inside the tool list (array order is kept: it is meaningful), so equal tool
    definitions always render to the same prompt text (stable prefix-cache key)."""
    def norm(v):
        if isinstance(v, dict):
            return {k: norm(v[k]) for k in sorted(v, key=str)}
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v
    return norm(tools) if tools else tools


def resolve_tool_choice(tools, tool_choice):
    """OpenAI `tool_choice` -> tool list handed to the template. "none" suppresses tools; a named function narrows the
    declared tools to that function (template hint). Everything else ("auto"/"required"/unknown) is accepted as-is."""
    if not tools or tool_choice is None:
        return tools or None
    if tool_choice == "none":
        return None
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name") if isinstance(tool_choice.get("function"), dict) else None
        if isinstance(name, str):
            keep = [t for t in tools if isinstance(t, dict) and (t.get("function", t) or {}).get("name") == name]
            if keep:
                return keep
    return tools


def parse_stop(stop, limit=8):
    """OpenAI `stop` (str | list[str] | None) -> list of non-empty strings, at most `limit`."""
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, (list, tuple)) or not all(isinstance(x, str) for x in stop):
        raise ValueError("stop must be a string or a list of strings")
    return [x for x in stop if x][:limit]


def _make_generation_extension():
    """Jinja extension for `{% generation %}...{% endgeneration %}` (HF training-mask tag): emits the body unchanged."""
    from jinja2 import nodes
    from jinja2.ext import Extension

    class _GenerationBlockExtension(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_passthrough"), [], [], body).set_lineno(lineno)

        def _passthrough(self, caller):
            return caller()

    return _GenerationBlockExtension


class ChatTemplateWrapper:
    def __init__(self, tokenizer_dir=None):
        self.env = self.template = None
        self._supports_effort_off = False
        self._src_has_reasoning_effort = False
        self._fallback_qwen4 = False
        self._fallback_empty_think = ""
        self._fallback_effort_header = False
        src = None
        if tokenizer_dir:
            d = Path(tokenizer_dir)
            try:
                if (d / "chat_template.jinja").exists():
                    src = (d / "chat_template.jinja").read_text(encoding="utf-8")
                elif (d / "tokenizer_config.json").exists():
                    ct = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8")).get("chat_template")
                    src = ct if isinstance(ct, str) else None
            except Exception:
                src = None
        if src:
            self._src_has_reasoning_effort = "reasoning_effort" in src
            self._supports_effort_off = "'off'" in src or '"off"' in src
            if (self._src_has_reasoning_effort and self._supports_effort_off) or ("<think></think>" in src):
                self._fallback_qwen4 = True
                self._fallback_empty_think = "<think></think>"
                self._fallback_effort_header = "Reasoning effort is set to " in src
            try:
                from jinja2.sandbox import ImmutableSandboxedEnvironment

                def raise_exception(msg):
                    raise ValueError(msg)
                self.env = ImmutableSandboxedEnvironment(
                    trim_blocks=True, lstrip_blocks=True,
                    extensions=["jinja2.ext.loopcontrols", _make_generation_extension()])
                self.env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
                self.env.globals.update(raise_exception=raise_exception,
                                        strftime_now=lambda fmt: time.strftime(fmt))
                self.template = self.env.from_string(src)
            except Exception as e:
                self.template = None
                if not (self._fallback_qwen4 and isinstance(e, ModuleNotFoundError)):
                    sys.stderr.write("[chat_codec] warning: chat template failed to compile (%s: %s); "
                                     "falling back to built-in ChatML\n" % (type(e).__name__, e))

    def render(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, **kw):
        tools = normalize_tools(tools)
        if messages and any(isinstance(m, dict) and m.get("role") == "developer" for m in messages):
            messages = [
                (dict(m, role="system") if isinstance(m, dict) and m.get("role") == "developer" else m)
                for m in messages
            ]
        if self.template is not None:
            effort = kw.pop("reasoning_effort", None)
            preserve = kw.pop("preserve_thinking", None)
            if effort is not None and not (isinstance(effort, str) and effort.strip()):
                effort = None
            if effort == "off" and not self._supports_effort_off:
                # templates without an 'off' level (e.g. Qwen3.8) only know enable_thinking
                enable_thinking = False
                effort = None
            elif effort is not None and not self._src_has_reasoning_effort:
                effort = None
            ctx = dict(messages=messages, tools=tools or None, add_generation_prompt=add_generation_prompt, **kw)
            if enable_thinking is not None:
                ctx["enable_thinking"] = enable_thinking
            if effort is not None:
                ctx["reasoning_effort"] = effort
            if preserve is not None:
                ctx["preserve_thinking"] = preserve
            return self.template.render(**ctx)
        if self._fallback_qwen4:
            effort = kw.get("reasoning_effort")
            if not (isinstance(effort, str) and effort.strip()):
                effort = None
            if enable_thinking is False or effort == "off":
                thinking, effort_eff = False, "off"
            else:
                thinking = True
                effort_eff = effort or "high"
            return self._chatml(
                messages, tools, add_generation_prompt, thinking,
                empty_think=self._fallback_empty_think,
                effort_header=(effort_eff if self._fallback_effort_header else None),
            )
        return self._chatml(messages, tools, add_generation_prompt, bool(enable_thinking))

    @staticmethod
    def _chatml(messages, tools, gen, thinking, empty_think="", effort_header=None):
        out = []
        # Consume one or more leading system/developer messages into a single leading system block.
        lead_sys_parts = []
        idx = 0
        while idx < len(messages) and messages[idx]["role"] in ("system", "developer"):
            lead_sys_parts.append(messages[idx].get("content") or "")
            idx += 1
        has_lead_sys = idx > 0
        sysmsg = "\n\n".join(p for p in lead_sys_parts if p)
        rest = messages[idx:] if has_lead_sys else messages
        if effort_header is not None:
            hdr = "Reasoning effort is set to %s." % effort_header
            body = (hdr + "\n\n" + sysmsg) if sysmsg else hdr
            if tools:
                spec = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
                out.append("%ssystem\n%s\n\n# Tools\n<tools>\n%s\n</tools>\nCall a tool with <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>%s\n"
                           % (IM_START, body, spec, IM_END))
            else:
                out.append("%ssystem\n%s%s\n" % (IM_START, body, IM_END))
            messages = rest
        elif tools:
            spec = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            out.append("%ssystem\n%s\n\n# Tools\n<tools>\n%s\n</tools>\nCall a tool with <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>%s\n"
                       % (IM_START, sysmsg, spec, IM_END))
            messages = rest
        elif has_lead_sys:
            out.append("%ssystem\n%s%s\n" % (IM_START, sysmsg, IM_END))
            messages = rest
        for m in messages:
            role, content = m["role"], m.get("content") or ""
            if role == "developer":
                role = "system"
            if role == "tool":
                out.append("%suser\n<tool_response>\n%s\n</tool_response>%s\n" % (IM_START, content, IM_END))
                continue
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc)
                content += "\n<tool_call>\n%s\n</tool_call>" % json.dumps(
                    {"name": fn.get("name"), "arguments": fn.get("arguments")}, ensure_ascii=False)
            out.append("%s%s\n%s%s\n" % (IM_START, role, content, IM_END))
        if gen:
            out.append(IM_START + "assistant\n" + ("<think>\n" if thinking else empty_think))
        return "".join(out)


def extract_messages_and_images(req):
    """OpenAI request -> (messages with image placeholders, [image source strings])."""
    msgs, images = [], []
    for m in req.get("messages") or []:
        if not isinstance(m, dict) or "role" not in m:
            raise ValueError("each message needs a role")
        c, out = m.get("content"), dict(m)
        if isinstance(c, list):
            parts = []
            for p in c:
                t = p.get("type") if isinstance(p, dict) else None
                if t in ("text", "input_text"):
                    parts.append(p.get("text", ""))
                elif t in ("image_url", "input_image"):
                    u = p.get("image_url", p.get("url"))
                    u = u.get("url") if isinstance(u, dict) else u
                    if not isinstance(u, str) or not u:
                        raise ValueError("image part without url")
                    images.append(u)
                    parts.append(IMAGE_PLACEHOLDER)
                else:
                    raise ValueError("unsupported content part: %r" % (t,))
            out["content"] = "".join(parts)
        elif c is None:
            out["content"] = ""
        if out.get("tool_calls"):
            tcs = []
            for tc in out["tool_calls"]:
                fn = dict(tc.get("function") or {})
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        fn["arguments"] = json.loads(a) if a.strip() else {}
                    except ValueError:
                        pass
                tcs.append({**tc, "function": fn})
            out["tool_calls"] = tcs
        msgs.append(out)
    if not msgs:
        raise ValueError("messages is empty")
    return msgs, images


def expand_image_tokens(ids, tok, encoded):
    """Expand each <vision_start><image_pad> into n_tok pads; literal pad text becomes plain (non-special) tokens.
    `encoded` is a list of (path, n_tokens) or ints."""
    counts = [e[1] if isinstance(e, (tuple, list)) else int(e) for e in encoded]
    pad = tok.encode(IMAGE_PAD, parse_special=True)[0]
    vs = tok.encode(VISION_START, parse_special=True)[0]
    literal = tok.encode(IMAGE_PAD, parse_special=False)
    out, k = [], 0
    for i, t in enumerate(ids):
        if t != pad:
            out.append(t)
        elif i > 0 and ids[i - 1] == vs:
            if k >= len(counts):
                raise ValueError("more image placeholders than images")
            out.extend([pad] * counts[k])
            k += 1
        else:
            out.extend(literal)
    if k != len(counts):
        raise ValueError("image count mismatch: %d placeholders, %d images" % (k, len(counts)))
    return out


def _holdback(buf, tags):
    """Length of the longest buf suffix that is a proper prefix of any tag."""
    best = 0
    for t in tags:
        for n in range(min(len(t) - 1, len(buf)), best, -1):
            if t.startswith(buf[-n:]):
                best = n
                break
    return best


class IncrementalOutputParser:
    def __init__(self, thinking=False, declared_tools=None):
        self.state = "reasoning" if thinking else "content"
        self.buf, self.body, self.lead = "", "", False
        self._emitted_content = False  # a stray leading </think> is only dropped before any answer text
        self.schemas = {}
        for t in declared_tools or []:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            if fn.get("name"):
                self.schemas[fn["name"]] = (fn.get("parameters") or {}).get("properties") or {}

    def feed(self, text):
        self.buf += text
        return self._drain(final=False)

    def finish(self):
        ev = self._drain(final=True)
        if self.state == "tool":
            ev += self._tool_events(self.body + self.buf)
            self.body = self.buf = ""
        return ev

    def _emit(self, kind, text, ev):
        if kind == "content" and self.lead:
            text = text.lstrip()
            if not text:
                return
            self.lead = False
        if text:
            if kind == "content" and text.strip():
                self._emitted_content = True
            ev.append((kind, text))

    def _drain(self, final):
        ev = []
        while True:
            if self.state == "tool":
                i = self.buf.find("</tool_call>")
                if i < 0:
                    keep = 0 if final else _holdback(self.buf, ["</tool_call>"])
                    self.body += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                    return ev
                self.body += self.buf[:i]
                self.buf = self.buf[i + len("</tool_call>"):]
                ev += self._tool_events(self.body)
                self.body, self.state = "", "content"
                continue
            if self.state == "reasoning":
                tags = ["</think>", "<think>"]
            elif self._emitted_content:
                tags = ["<think>", "<tool_call>"]
            else:
                tags = ["<think>", "<tool_call>", "</think>"]
            pos = [(self.buf.find(t), t) for t in tags if self.buf.find(t) >= 0]
            if not pos:
                keep = 0 if final else _holdback(self.buf, tags)
                self._emit(self.state, self.buf[:len(self.buf) - keep], ev)
                self.buf = self.buf[len(self.buf) - keep:]
                return ev
            i, tag = min(pos)
            if tag == "</think>" and self.state == "content":
                if self.buf[:i].strip():
                    # a </think> after real answer text is literal output: keep it
                    self._emit("content", self.buf[:i + len(tag)], ev)
                else:
                    self.lead = True  # stray bare </think> from a non-thinking template: drop it
                self.buf = self.buf[i + len(tag):]
                continue
            self._emit(self.state, self.buf[:i], ev)
            self.buf = self.buf[i + len(tag):]
            if tag == "</think>":
                self.state, self.lead = "content", True
            elif tag == "<tool_call>":
                self.state = "tool"
            # a literal <think> opener is dropped; the state is kept

    def _convert(self, name, key, val):
        val = re.sub(r"^\n|\n$", "", val)
        typ = (self.schemas.get(name, {}).get(key) or {}).get("type")
        if typ == "string":
            return val
        try:
            return json.loads(val)
        except ValueError:
            return val

    def _tool_events(self, body):
        raw = body.strip()
        call = None
        if "<function=" in raw:
            m = re.search(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", raw, re.S)
            if m:
                name = m.group(1)
                args = {k.strip(): self._convert(name, k.strip(), v)
                        for k, v in re.findall(r"<parameter=([^>]+)>(.*?)</parameter>", m.group(2), re.S)}
                call = (name, args)
        else:
            s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            try:
                o = json.loads(s)
                a = o.get("arguments", o.get("parameters", {}))
                if isinstance(a, str):
                    a = json.loads(a) if a.strip() else {}
                if isinstance(o.get("name"), str) and isinstance(a, dict):
                    call = (o["name"], a)
            except (ValueError, AttributeError):
                pass
        if call is None:
            return [("content", "<tool_call>%s</tool_call>" % body)] if raw else []
        return [("tool_call", {"id": "call_" + uuid.uuid4().hex[:24], "name": call[0], "arguments": call[1]})]


class StopSequenceFilter:
    """Cuts content at the first `stop` string; text that could still turn into a stop string is held back."""

    def __init__(self, stops):
        self.stops, self.buf, self.hit = list(stops), "", False

    def feed(self, text):
        if self.hit or not self.stops:
            return "" if self.hit else text
        self.buf += text
        pos = [i for i in (self.buf.find(s) for s in self.stops) if i >= 0]
        if pos:
            out, self.buf, self.hit = self.buf[:min(pos)], "", True
            return out
        keep = _holdback(self.buf, self.stops)
        out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        return out

    def flush(self):
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


class IncrementalTokenDecoder:
    """O(1)-per-token detokenizer. Pending tokens are decoded together with the last committed token as left context
    (so BPE/SentencePiece leading-space handling stays exact); a trailing U+FFFD (split multi-byte char) is held until it
    resolves, or force-flushed after MAX_PENDING tokens."""
    MAX_PENDING = 8
    BAD = chr(0xFFFD)

    def __init__(self, tok):
        self.tok, self.ctx, self.ctx_text, self.buf = tok, None, "", []

    def _text(self):
        if self.ctx is None:
            return self.tok.decode(self.buf)
        full = self.tok.decode([self.ctx] + self.buf)
        return full[len(self.ctx_text):] if full.startswith(self.ctx_text) else self.tok.decode(self.buf)

    def _commit(self, text):
        self.ctx = self.buf[-1]
        self.ctx_text = self.tok.decode([self.ctx])
        self.buf = []
        return text

    def push(self, tid):
        self.buf.append(int(tid))
        text = self._text()
        if text.endswith(self.BAD) and len(self.buf) <= self.MAX_PENDING:
            return ""
        return self._commit(text)

    def flush(self):
        return self._commit(self._text()) if self.buf else ""


class LockedTokenizer:
    """Serialises encode/decode of a tokenizer that may not be thread-safe; proxies every other attribute."""

    def __init__(self, tok):
        self._tok, self._mu = tok, threading.RLock()

    def encode(self, text, parse_special=True):
        with self._mu:
            return self._tok.encode(text, parse_special=parse_special)

    def encode_plain_spans(self, text, plain_spans):
        with self._mu:
            return encode_with_plain_spans(self._tok, text, plain_spans)

    def decode(self, ids):
        with self._mu:
            return self._tok.decode(ids)

    def __getattr__(self, name):
        return getattr(self._tok, name)


def _common_prefix_len(a, b):
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n                                    # a[:lo] == b[:lo]; a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


class PromptTokenCache:
    """Rendered prompt -> token ids, LRU. A new prompt reuses the token prefix of a cached one only up to a turn
    boundary (`<|im_end|>` + newline directly followed by `<|im_start|>`), and the tokenizer is probed once to confirm that
    specials split the text (so segment-wise encoding == whole encoding). Anything doubtful falls back to a full encode."""

    def __init__(self, tok, maxsize=32, verify=None):
        self.tok, self.maxsize = tok, maxsize
        self.verify = (os.environ.get("ARCHI_PROMPT_CACHE_VERIFY") == "1") if verify is None else bool(verify)
        self.mu = threading.Lock()
        self.entries = OrderedDict()                 # text -> (array('i') ids, [(char_pos, token_pos)])
        self.exact_hits = self.prefix_hits = self.misses = self.verify_fail = 0
        self._ids = self._safe = None

    def stats(self):
        return {"size": len(self.entries), "max": self.maxsize, "exact_hits": self.exact_hits,
                "prefix_hits": self.prefix_hits, "misses": self.misses, "verify_fail": self.verify_fail,
                "partial_reuse_enabled": bool(self._probe())}

    def _probe(self):
        if self._safe is None:
            try:
                one = {k: self.tok.encode(v, parse_special=True) for k, v in
                       (("end", IM_END), ("start", IM_START), ("nl", "\n"))}
                ok = all(len(v) == 1 for v in one.values())
                if ok:
                    s1 = "a b\n" + IM_END + "\n"
                    s2 = IM_START + "user\nhi there" + IM_END + "\n" + IM_START + "x"
                    ok = self.tok.encode(s1 + s2, parse_special=True) == (
                        self.tok.encode(s1, parse_special=True) + self.tok.encode(s2, parse_special=True))
                self._ids, self._safe = {k: v[0] for k, v in one.items()}, ok
            except Exception:
                self._safe = False
        return self._safe

    def _bounds(self, text, ids):
        end, start, nl = self._ids["end"], self._ids["start"], self._ids["nl"]
        occ, i = [], text.find(IM_END)
        while i >= 0:
            occ.append(i)
            i = text.find(IM_END, i + len(IM_END))
        tpos = [j for j, t in enumerate(ids) if t == end]
        if len(occ) != len(tpos):
            return []
        out = []
        for ci, tj in zip(occ, tpos):
            b = ci + len(IM_END)
            if (text.startswith("\n" + IM_START, b) and tj + 2 < len(ids) and ids[tj + 1] == nl
                    and ids[tj + 2] == start):
                out.append((b + 1, tj + 2))
        return out

    def _store(self, text, ids):
        bounds = self._bounds(text, ids) if self._probe() else []
        with self.mu:
            for k in [k for k in self.entries if text.startswith(k)]:      # superseded by the longer text
                del self.entries[k]
            self.entries[text] = (array("i", ids), bounds)
            while len(self.entries) > self.maxsize:
                self.entries.popitem(last=False)

    def encode(self, text):
        """-> (ids, hit). `hit` is True when cached tokens were reused (exact or turn-boundary prefix)."""
        with self.mu:
            e = self.entries.get(text)
            if e is not None:
                self.entries.move_to_end(text)
                self.exact_hits += 1
                return e[0].tolist(), True
            snap = list(self.entries.items()) if self._safe is not False else []
        best = None                                   # (token_pos, char_pos, ids_array)
        if snap and self._probe():
            for k, (kids, bounds) in snap:
                if not bounds:
                    continue
                lim = _common_prefix_len(k, text)
                for cpos, tpos in reversed(bounds):
                    if cpos <= lim and text.startswith(IM_START, cpos):
                        if best is None or tpos > best[0]:
                            best = (tpos, cpos, kids)
                        break
        if best is not None:
            tpos, cpos, kids = best
            ids = kids[:tpos].tolist() + list(self.tok.encode(text[cpos:], parse_special=True))
            if self.verify and ids != list(self.tok.encode(text, parse_special=True)):
                with self.mu:
                    self.verify_fail += 1
                best = None
            else:
                with self.mu:
                    self.prefix_hits += 1
                self._store(text, ids)
                return ids, True
        ids = list(self.tok.encode(text, parse_special=True))
        with self.mu:
            self.misses += 1
        self._store(text, ids)
        return ids, False


# ---- Opt-in shared-prefix / teacher-forcing (`architec_prefix` -> engine `pin=N`) ----------------------

ARCHITEC_PREFIX_LITERAL_TAGS = ("<think>", "</think>", IM_START, IM_END, EOT)
STRATA_PREFIX_LITERAL_TAGS = ARCHITEC_PREFIX_LITERAL_TAGS  # hidden compat alias


def _unique_marker(base, haystack):
    m = base
    n = 0
    while m in haystack:
        n += 1
        m = f"{base}{n}\u0001"
    return m


def _collect_strings(obj, out):
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_strings(v, out)


def _mark_str(text, tags):
    for t, mk in tags.items():
        if t in text:
            text = text.replace(t, mk)
    return text


def _mark_deep(obj, tags):
    if isinstance(obj, str):
        return _mark_str(obj, tags)
    if isinstance(obj, dict):
        return {k: _mark_deep(v, tags) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_mark_deep(v, tags) for v in obj]
    return obj


def _mark_message_literals(messages, tools):
    """Replace literal think/control tags inside message/tool text with unique placeholders so template-emitted
    specials stay special while user-supplied literals encode as plain text."""
    chunks = []
    _collect_strings(messages, chunks)
    _collect_strings(tools, chunks)
    joined = "\n".join(chunks)
    present = [t for t in ARCHITEC_PREFIX_LITERAL_TAGS if t in joined]
    if not present:
        return messages, tools, {}
    tags = {}
    for idx, t in enumerate(present):
        tags[t] = _unique_marker(f"\u0001archi-lit-{idx}\u0001", joined)
    out = []
    for m in messages:
        nm = dict(m)
        content = nm.get("content")
        for k, v in nm.items():
            if k != "role":
                nm[k] = _mark_deep(v, tags)
        if nm.get("role") == "assistant" and isinstance(content, str):
            stripped = content.lstrip()
            if stripped.startswith("<think>") and "</think>" in content:
                i = content.index("<think>") + len("<think>")
                j = content.index("</think>")
                nm["content"] = content[:i] + _mark_str(content[i:j], tags) + "</think>" + _mark_str(content[j + len("</think>"):], tags)
        out.append(nm)
    return out, _mark_deep(tools, tags), tags


def _unmark_prompt_literals(prompt, tags):
    if not tags:
        return prompt, []
    rev = {mk: t for t, mk in tags.items()}
    pat = re.compile("|".join(re.escape(mk) for mk in rev))
    out, spans, pos, cur = [], [], 0, 0
    for m in pat.finditer(prompt):
        seg = prompt[pos:m.start()]
        out.append(seg)
        cur += len(seg)
        tag = rev[m.group(0)]
        out.append(tag)
        spans.append((cur, cur + len(tag)))
        cur += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


def encode_with_plain_spans(tok, text, plain_spans):
    """Encode `text` keeping `plain_spans` as ordinary text (preserving BPE merges with adjacent chars)."""
    if not plain_spans:
        return list(tok.encode(text, parse_special=True))
    if hasattr(tok, "encode_plain_spans"):
        return list(tok.encode_plain_spans(text, plain_spans))
    # Fallback for external tokenizers without encode_plain_spans: split only at non-plain special tokens.
    pat = re.compile("|".join(re.escape(s) for s in SPECIALS))
    out, pos = [], 0
    for m in pat.finditer(text):
        s, e = m.start(), m.end()
        if any(ps <= s and e <= pe for ps, pe in plain_spans):
            continue
        if s > pos:
            out.extend(tok.encode(text[pos:s], parse_special=False))
        out.extend(tok.encode(m.group(0), parse_special=True))
        pos = e
    if pos < len(text):
        out.extend(tok.encode(text[pos:], parse_special=False))
    return out


def validate_architec_prefix(spec):
    """Validate opt-in `architec_prefix` request field; raise ValueError (-> HTTP 400) on malformed schema."""
    keys = ("messages", "message", "chars", "tokens")
    if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
            set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
        raise ValueError('architec_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} '
                         '(the first N characters of message I) or {"tokens": N}')
    for k, v in spec.items():
        if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
            raise ValueError(f"architec_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")


def render_and_encode_with_literal_protection(tmpl, tok, messages, tools, add_generation_prompt, enable_thinking, cut_marker=None,
                                              reasoning_effort=None, preserve_thinking=None):
    """Render prompt with literal protection for user-supplied control/think tags, optionally cut at `cut_marker`,
    and return `(prompt_text, token_ids)`."""
    marked_msgs, marked_tools, tags = _mark_message_literals(messages, tools)
    prompt = tmpl.render(marked_msgs, marked_tools, add_generation_prompt, enable_thinking,
                         reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking)
    if cut_marker is not None:
        cut = prompt.find(cut_marker)
        if cut >= 0:
            prompt = prompt[:cut]
    prompt, spans = _unmark_prompt_literals(prompt, tags)
    ids = encode_with_plain_spans(tok, prompt, spans)
    return prompt, ids


def resolve_architec_prefix(spec, messages, tools, enable_thinking, ids, tmpl, tok, has_images=False,
                            reasoning_effort=None, preserve_thinking=None):
    """Resolve validated `architec_prefix` to `{"tokens": N}` for engine `pin=N`, or `{}` when unusable (logged, never refused)."""
    validate_architec_prefix(spec)
    if has_images:
        print("[architec] architec_prefix ignored: the request has images", flush=True)
        return {}
    what = ",".join(f"{k}={v}" for k, v in spec.items())

    def lcp(a, b):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    if "tokens" in spec:
        n = spec["tokens"]
    elif "messages" in spec:
        k = spec["messages"]
        if k >= len(messages):
            print(f"[architec] architec_prefix.messages={k} ignored: the request has {len(messages)} message(s) and "
                  "the prefix must leave at least the last one", flush=True)
            return {}
        _, head = render_and_encode_with_literal_protection(tmpl, tok, messages[:k], tools, False, enable_thinking,
                                                    reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking)
        n = lcp(head, ids)
    else:
        i, chars = spec["message"], spec["chars"]
        text = messages[i].get("content") if 0 <= i < len(messages) else None
        if not isinstance(text, str) or chars > len(text):
            print(f"[architec] architec_prefix ignored: message {i} has no text of {chars} characters", flush=True)
            return {}
        chunks = []
        _collect_strings(messages[:i + 1], chunks)
        marker = _unique_marker("\u0001archi-prefix-end\u0001", "\n".join(chunks))
        cut_msgs = messages[:i] + [{**messages[i], "content": text[:chars] + marker}]
        _, head = render_and_encode_with_literal_protection(tmpl, tok, cut_msgs, tools, False, enable_thinking, cut_marker=marker,
                                                    reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking)
        n = lcp(head, ids)

    if n < 1 or n >= len(ids) - 1:
        print(f"[architec] architec_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
              f"(common start {n})", flush=True)
        return {}
    return {"tokens": n}


# Hidden backward-compat aliases (pre-1.2.0 names).
validate_strata_prefix = validate_architec_prefix
resolve_strata_prefix = resolve_architec_prefix
