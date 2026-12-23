# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1-Flash-1214 official chat protocol, DSML parallel tool calling, and image span codec.

Pure Python standard library only (zero third-party dependencies).
Implements the verified DeepSeek-V4.1-Flash-1214 chat_template.jinja & encoding specification:
  - thinking_mode ("thinking" | "chat") and continuous reasoning_effort (1..100 or "low"/"medium"/"high"/"max")
  - drop_thinking (default True; automatically disabled when tools are declared)
  - mid-conversation system messages (<｜System｜>...<｜Assistant｜><think|</think>) and <｜latest_reminder｜>
  - OpenAI tools rendering and ｜DSML｜ parallel single-turn tool_calls encoding & incremental SSE/batch parsing
  - <｜deepseek_image｜> (token 129264) extraction and .sve token span expansion with literal-injection protection
  - response_format schema instruction rendering coordinated with own/serve/structured_output.py
"""
import copy
import json
import re
import uuid
from pathlib import Path

# ---- Special token strings (verified against DeepSeek-V4.1-Flash-1214 GGUF shard 1) ----
BOS_TOKEN = "<｜begin▁of▁sentence｜>"
EOS_TOKEN = "<｜end▁of▁sentence｜>"
THINK_START = "<think>"
THINK_END = "</think>"
DSML_TOKEN = "｜DSML｜"
SYSTEM_SP = "<｜System｜>"
USER_SP = "<｜User｜>"
ASSISTANT_SP = "<｜Assistant｜>"
BEGIN_SYS_SP = "<｜begin▁sys｜>"
END_SYS_SP = "<｜end▁sys｜>"
LATEST_REMINDER_SP = "<｜latest_reminder｜>"
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

_GROUNDING_TOKENS = (
    "<｜/polygon｜>", "<｜polygon｜>",
    "<｜/point｜>", "<｜point｜>",
    "<｜/box｜>", "<｜box｜>",
    "<｜/ref｜>", "<｜ref｜>",
)
_GROUNDING_RE = re.compile("|".join(re.escape(t) for t in _GROUNDING_TOKENS))

_TASK_SP_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}

_EFFORT_MAP = {
    "none": 75,
    "minimal": 50,
    "low": 50,
    "medium": 75,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}

# Primary DS4.1 DSML tag names (leading space after ｜DSML｜ per official 1214 template).
_DSML_CALLS_OPEN = f"<{DSML_TOKEN} calls>"
_DSML_CALLS_CLOSE = f"</{DSML_TOKEN} calls>"
_DSML_INVOKE_PREFIX = f"<{DSML_TOKEN} invoke"
_DSML_INVOKE_CLOSE = f"</{DSML_TOKEN} invoke>"
_DSML_PARAM_PREFIX = f"<{DSML_TOKEN} parameter"
_DSML_PARAM_CLOSE = f"</{DSML_TOKEN} parameter>"

# Compatibility fallback openings (legacy V4 / <dsml:function_calls> forms)
_ALT_CALLS_OPENERS = (
    _DSML_CALLS_OPEN,
    f"<{DSML_TOKEN}function_calls>",
    "<dsml:function_calls>",
    "<dsml:calls>",
)


def _unwrap_tok(tok):
    return getattr(tok, "_t", tok)


def is_deepseek41_model(tok=None, tmpl=None, cfg=None) -> bool:
    """Detect whether the served model uses the DeepSeek-V4.1-Flash-1214 protocol."""
    if isinstance(cfg, dict):
        proto = str(cfg.get("protocol") or cfg.get("model_family") or "").lower().strip()
        if proto in ("deepseek41", "ds4", "ds41", "deepseek-v4.1"):
            return True
        if proto in ("qwen", "qwen3", "qwen4", "chatml"):
            return False
        exe = str(cfg.get("exe") or "").lower()
        if "architec-ds4" in exe:
            return True
    raw = _unwrap_tok(tok)
    vocab = getattr(raw, "vocab", None)
    if isinstance(vocab, dict) and IMAGE_PLACEHOLDER in vocab and DSML_TOKEN in vocab:
        return True
    if tmpl is not None:
        tdir = getattr(tmpl, "dir", None)
        if tdir:
            ct = Path(tdir) / "chat_template.jinja"
            if ct.is_file():
                try:
                    head = ct.read_text(encoding="utf-8", errors="ignore")[:512]
                    if IMAGE_PLACEHOLDER in head or "DS41" in head:
                        return True
                except OSError:
                    pass
    return False


# ---- Span-tracked prompt builder (prevents user-text control-token spoofing) ----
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
        if not token:
            return
        s = self.length
        self.parts.append(token)
        self.length += len(token)
        self.spans.append((s, self.length))

    def add_assistant_text(self, text: str):
        """Append assistant text while marking the 8 grounding tokens as special spans."""
        if not text:
            return
        base = self.length
        self.parts.append(text)
        self.length += len(text)
        for m in _GROUNDING_RE.finditer(text):
            self.spans.append((base + m.start(), base + m.end()))

    def add_sub(self, sub: "_SpanPrompt"):
        if not sub.parts:
            return
        base = self.length
        self.parts.extend(sub.parts)
        for s, e in sub.spans:
            self.spans.append((base + s, base + e))
        self.length += sub.length

    def build(self):
        return "".join(self.parts), tuple(sorted(self.spans))


def _to_json(val) -> str:
    try:
        return json.dumps(val, ensure_ascii=False)
    except Exception:
        return json.dumps(val, ensure_ascii=True)


def _split_tool_name(name: str, namespace=None):
    if isinstance(namespace, dict):
        namespace = namespace.get("name")
    prefix, sep, bare = str(name).partition("::")
    if sep:
        if namespace is not None and namespace != prefix:
            raise ValueError(f"Conflicting tool namespaces: {namespace} != {prefix}")
        namespace, name = prefix, bare
    if "::" in name:
        raise ValueError(f"Tool name must not contain '::': {name}")
    if namespace is not None and "::" in str(namespace):
        raise ValueError(f"Tool namespace must not contain '::': {namespace}")
    return namespace, name


def _qualified_name(name: str, namespace=None) -> str:
    ns, bare = _split_tool_name(name, namespace)
    return bare if ns is None else f"{ns}::{bare}"


def resolve_thinking_and_effort(req=None, *, thinking_mode=None, enable_thinking=None, reasoning_effort=None):
    """Resolve (thinking_mode: 'thinking'|'chat', budget: int in 1..100) matching DS4.1 chat_template.jinja."""
    req = req or {}
    kw = req.get("chat_template_kwargs") or {}
    if thinking_mode is None:
        thinking_mode = req.get("thinking_mode", kw.get("thinking_mode"))
    if enable_thinking is None:
        enable_thinking = kw.get("enable_thinking", req.get("enable_thinking"))
    thinking_flag = req.get("thinking", kw.get("thinking"))
    if reasoning_effort is None:
        reasoning_effort = req.get("reasoning_effort", kw.get("reasoning_effort"))

    if thinking_mode is None:
        if isinstance(thinking_flag, bool):
            thinking_mode = "thinking" if thinking_flag else "chat"
        elif enable_thinking is not None:
            thinking_mode = "thinking" if bool(enable_thinking) else "chat"
        else:
            thinking_mode = "chat" if reasoning_effort == "none" else "thinking"
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f'Invalid thinking_mode `{thinking_mode}`, should be "chat" or "thinking"')

    if reasoning_effort is None:
        reasoning_effort = "high"
    if isinstance(reasoning_effort, str) and reasoning_effort in _EFFORT_MAP:
        budget = _EFFORT_MAP[reasoning_effort]
    elif isinstance(reasoning_effort, int) and not isinstance(reasoning_effort, bool) and 1 <= reasoning_effort <= 100:
        budget = int(reasoning_effort)
    else:
        raise ValueError(f"Invalid reasoning_effort: {reasoning_effort!r} (expected int 1..100 or low/medium/high/max)")
    return thinking_mode, budget


def _render_tools_section(tool_list) -> _SpanPrompt:
    sp = _SpanPrompt()
    schemas = []
    for tool in tool_list:
        fn = dict(tool.get("function") if isinstance(tool, dict) and "function" in tool else tool)
        ns = tool.get("namespace") if isinstance(tool, dict) and tool.get("namespace") is not None else fn.get("namespace")
        qname = _qualified_name(fn.get("name", ""), ns)
        out_fn = {}
        for k, v in fn.items():
            if k == "namespace":
                continue
            if k == "name":
                v = qname
            elif k == "description" and isinstance(ns, dict) and ns.get("description"):
                v = str(ns["description"]) + "\n" + str(v or "")
            out_fn[k] = v
        if "name" not in out_fn:
            out_fn["name"] = qname
        if "description" not in out_fn and isinstance(ns, dict) and ns.get("description"):
            out_fn["description"] = str(ns["description"]) + "\n"
        schemas.append(_to_json(out_fn))

    sp.add_plain(
        "## Tools\n\n"
        'You have access to a set of tools to help answer the user\'s question. '
        'You can invoke tools by writing a "<'
    )
    sp.add_special(DSML_TOKEN)
    sp.add_plain(' calls>" block like the following:\n\n<')
    sp.add_special(DSML_TOKEN)
    sp.add_plain(" calls>\n<")
    sp.add_special(DSML_TOKEN)
    sp.add_plain(' invoke name="$TOOL_NAME">\n<')
    sp.add_special(DSML_TOKEN)
    sp.add_plain(' parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</')
    sp.add_special(DSML_TOKEN)
    sp.add_plain(" parameter>\n...\n</")
    sp.add_special(DSML_TOKEN)
    sp.add_plain(" invoke>\n<")
    sp.add_special(DSML_TOKEN)
    sp.add_plain(' invoke name="$TOOL_NAME2">\n...\n</')
    sp.add_special(DSML_TOKEN)
    sp.add_plain(" invoke>\n</")
    sp.add_special(DSML_TOKEN)
    sp.add_plain(
        " calls>\n\n"
        'String parameters should be specified as is and set `string="true"`. '
        'For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\n'
        "If thinking_mode is enabled (triggered by "
    )
    sp.add_special(THINK_START)
    sp.add_plain("), you MUST output your complete reasoning inside ")
    sp.add_special(THINK_START)
    sp.add_plain("...")
    sp.add_special(THINK_END)
    sp.add_plain(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ")
    sp.add_special(THINK_END)
    sp.add_plain(" with tool calls or final response.\n\n### Available Tool Schemas\n\n")
    sp.add_plain("\n".join(schemas))
    sp.add_plain("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n")
    return sp


def _extract_img_source(block: dict) -> str:
    btype = block.get("type")
    if btype in ("image_url", "input_image"):
        u = block.get("image_url", block.get("url"))
        if isinstance(u, dict):
            u = u.get("url", "")
        if not isinstance(u, str) or not u:
            raise ValueError("image block without url")
        return u
    # Anthropic / internal image block
    if isinstance(block.get("url"), str) and block["url"]:
        return block["url"]
    if isinstance(block.get("data"), str) and block["data"]:
        return "data:image/png;base64," + block["data"]
    src = block.get("source")
    if isinstance(src, dict):
        if src.get("data"):
            mt = src.get("media_type") or "image/png"
            return f"data:{mt};base64,{src['data']}"
        if src.get("url"):
            return str(src["url"])
    raise ValueError("image block does not contain a valid source")


def _is_image_block(block) -> bool:
    return isinstance(block, dict) and block.get("type") in ("image", "image_url", "input_image")


def _preprocess_messages(raw_messages, tools=None, response_format=None):
    """Merge tool messages into user content_blocks, reorder tool results by call order, attach top-level tools/rf."""
    merged = []
    for raw in raw_messages:
        if not isinstance(raw, dict) or "role" not in raw:
            raise ValueError("each message needs a role")
        msg = copy.deepcopy(raw)
        role = msg["role"]
        # OpenAI-compatible "developer" role maps to DS4.1 "system" role.
        if role == "developer":
            role = "system"
            msg["role"] = "system"
        content = msg.get("content")
        if role == "user" and msg.get("content_blocks") is not None:
            content = msg["content_blocks"]
        elif role == "tool" and msg.get("content_blocks") and not isinstance(content, str):
            content = msg["content_blocks"]
        is_blocks = isinstance(content, list)

        if isinstance(content, str) and IMAGE_PLACEHOLDER in content:
            raise ValueError(f"Message content contains image special token {IMAGE_PLACEHOLDER}")
        rc = msg.get("reasoning_content") if msg.get("reasoning_content") is not None else msg.get("thinking")
        if isinstance(rc, str) and IMAGE_PLACEHOLDER in rc:
            raise ValueError(f"reasoning_content contains image special token {IMAGE_PLACEHOLDER}")

        prev = merged[-1] if merged else None
        if role == "tool":
            tc_val = content if is_blocks else ("None" if content is None and "content" in msg else (content or ""))
            tblock = {"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""), "content": tc_val}
            if prev is not None and prev["role"] == "user":
                prev["content_blocks"].append(tblock)
            else:
                merged.append({"role": "user", "content_blocks": [tblock]})
        elif role == "user":
            if is_blocks and len(content) == 0 and msg.get("content_blocks") is not None and isinstance(msg.get("content"), str):
                blocks = [{"type": "text", "text": msg["content"]}]
            else:
                blocks = content if is_blocks else [{"type": "text", "text": content or ""}]
            if prev is not None and prev["role"] == "user" and prev.get("task") is None:
                prev["content_blocks"].extend(blocks)
            else:
                msg["content_blocks"] = blocks
                merged.append(msg)
        elif role == "system":
            # Merge consecutive plain-text system/developer messages (e.g. [system, developer, user])
            # into one system block so tools/response_format attach cleanly without duplicate SYSTEM_SP.
            if (
                prev is not None
                and prev["role"] == "system"
                and prev.get("task") is None
                and msg.get("task") is None
                and not isinstance(prev.get("content"), list)
                and not is_blocks
                and not msg.get("tools")
                and not msg.get("response_format")
            ):
                p_txt = "" if prev.get("content") is None else str(prev.get("content"))
                m_txt = "" if content is None else str(content)
                if p_txt and m_txt:
                    prev["content"] = p_txt + "\n\n" + m_txt
                elif m_txt:
                    prev["content"] = m_txt
            else:
                merged.append(msg)
        else:
            merged.append(msg)

    if tools or response_format:
        if not (merged and merged[0]["role"] == "system"):
            merged.insert(0, {"role": "system", "content": ""})
        if tools and not merged[0].get("tools"):
            merged[0]["tools"] = tools
        if response_format and not merged[0].get("response_format"):
            merged[0]["response_format"] = response_format

    # Reorder tool_result blocks to match preceding assistant.tool_calls ID order.
    last_ids = {}
    for m in merged:
        if m["role"] == "assistant" and m.get("tool_calls"):
            last_ids = {}
            for idx, tc in enumerate(m["tool_calls"]):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = tc.get("id") or fn.get("id", "")
                if tc_id:
                    last_ids[tc_id] = idx
        elif m["role"] == "user" and m.get("content_blocks"):
            tblocks = [b for b in m["content_blocks"] if isinstance(b, dict) and b.get("type") == "tool_result"]
            if len(tblocks) > 1 and last_ids:
                sorted_tb = sorted(tblocks, key=lambda b: last_ids.get(b.get("tool_use_id", ""), 0))
                si = 0
                new_b = []
                for b in m["content_blocks"]:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        new_b.append(sorted_tb[si])
                        si += 1
                    else:
                        new_b.append(b)
                m["content_blocks"] = new_b
    return merged


def _find_last_user_and_has_tools(msgs):
    last_user = -1
    has_tools = False
    for idx, m in enumerate(msgs):
        role = m["role"]
        starts_turn = (role == "system" and idx > 0)
        if role == "user":
            blocks = m.get("content_blocks") or []
            starts_turn = (not blocks) or any(
                isinstance(b, dict) and b.get("type") in ("text", "input_text", "image", "image_url", "input_image")
                for b in blocks
            )
        if starts_turn:
            last_user = idx
        if m.get("tools"):
            has_tools = True
    return last_user, has_tools


def _append_text_with_optional_inline_sys(sp: _SpanPrompt, text: str):
    """Append plain text; preserve explicit <｜begin▁sys｜> / <｜end▁sys｜> markers if present."""
    if not text:
        return
    if BEGIN_SYS_SP not in text and END_SYS_SP not in text:
        sp.add_plain(text)
        return
    pat = re.compile("(" + re.escape(BEGIN_SYS_SP) + "|" + re.escape(END_SYS_SP) + ")")
    for part in pat.split(text):
        if not part:
            continue
        if part in (BEGIN_SYS_SP, END_SYS_SP):
            sp.add_special(part)
        else:
            sp.add_plain(part)


def render_ds41_messages(
    messages,
    *,
    tools=None,
    response_format=None,
    thinking_mode=None,
    enable_thinking=None,
    reasoning_effort=None,
    drop_thinking=True,
    add_generation_prompt=True,
    add_bos=True,
):
    """Render OpenAI/DS4.1 messages into `(prompt_text, special_spans, images, is_thinking)`."""
    if not messages:
        raise ValueError("messages is empty")
    tmode, budget = resolve_thinking_and_effort(
        thinking_mode=thinking_mode,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    thinking = (tmode == "thinking")
    msgs = _preprocess_messages(messages, tools=tools, response_format=response_format)
    last_user, has_tools = _find_last_user_and_has_tools(msgs)
    effective_drop = bool(drop_thinking) and not has_tools

    if thinking and effective_drop:
        keep_roles = {"user", "system", "tool", "latest_reminder", "direct_search_results", "assistant"}
        kept = [m for i, m in enumerate(msgs) if m["role"] in keep_roles or i >= last_user]
        if len(kept) != len(msgs):
            msgs = kept
            last_user, _ = _find_last_user_and_has_tools(msgs)

    sp = _SpanPrompt()
    images = []
    if add_bos:
        sp.add_special(BOS_TOKEN)

    def _emit_blocks(blocks, out_sp: _SpanPrompt):
        first = True
        for b in blocks:
            if not isinstance(b, dict):
                continue
            bt = b.get("type")
            if not first:
                out_sp.add_plain("\n\n")
            first = False
            if bt in ("text", "input_text"):
                txt = b.get("text") or ""
                if IMAGE_PLACEHOLDER in txt:
                    raise ValueError(f"Text block contains image placeholder {IMAGE_PLACEHOLDER}")
                _append_text_with_optional_inline_sys(out_sp, txt)
            elif _is_image_block(b):
                images.append(_extract_img_source(b))
                out_sp.add_special(IMAGE_PLACEHOLDER)
            elif bt == "tool_result":
                tc = b.get("content", "")
                out_sp.add_plain("<tool_result>")
                if isinstance(tc, list):
                    _emit_blocks(tc, out_sp)
                else:
                    s_tc = "" if tc is None else str(tc)
                    if IMAGE_PLACEHOLDER in s_tc:
                        raise ValueError(f"tool_result contains image placeholder {IMAGE_PLACEHOLDER}")
                    out_sp.add_plain(s_tc)
                out_sp.add_plain("</tool_result>")
            else:
                out_sp.add_plain(f"[Unsupported {bt}]")

    n_msgs = len(msgs)
    for idx, m in enumerate(msgs):
        role = m["role"]
        if idx == 0:
            if thinking or role == "system":
                sp.add_special(SYSTEM_SP)
            if thinking:
                sp.add_plain(
                    f"Reasoning Effort: {budget} "
                    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                )

        if role == "system":
            if idx > 0:
                sp.add_special(SYSTEM_SP)
            c = m.get("content")
            if isinstance(c, list):
                _emit_blocks(c, sp)
            elif c:
                _append_text_with_optional_inline_sys(sp, str(c))
            if m.get("tools"):
                sp.add_plain("\n\n")
                sp.add_sub(_render_tools_section(m["tools"]))
            if m.get("response_format"):
                rf_obj = m["response_format"]
                schema_payload = rf_obj.get("schema", rf_obj) if isinstance(rf_obj, dict) and rf_obj.get("type") == "json_schema" and "schema" in rf_obj else rf_obj
                sp.add_plain(
                    "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"
                    + _to_json(schema_payload)
                )

        elif role == "user":
            sp.add_special(USER_SP)
            _emit_blocks(m.get("content_blocks") or [], sp)

        elif role == "latest_reminder":
            sp.add_special(LATEST_REMINDER_SP)
            c = m.get("content")
            if isinstance(c, list):
                _emit_blocks(c, sp)
            elif c:
                sp.add_plain(str(c))

        elif role == "assistant":
            prev_has_task = idx > 0 and msgs[idx - 1].get("task") is not None
            if thinking and not prev_has_task and (not effective_drop or idx > last_user):
                rc = m.get("reasoning_content") if m.get("reasoning_content") is not None else m.get("thinking")
                if rc:
                    sp.add_assistant_text(str(rc))
                sp.add_special(THINK_END)
            c = m.get("content")
            if isinstance(c, list):
                _emit_blocks(c, sp)
            elif c:
                sp.add_assistant_text(str(c))
            if m.get("tool_calls"):
                sp.add_plain("\n\n<")
                sp.add_special(DSML_TOKEN)
                sp.add_plain(" calls>\n")
                for tc_i, tc in enumerate(m["tool_calls"]):
                    if tc_i > 0:
                        sp.add_plain("\n")
                    fn = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else tc
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        parsed_args = args
                        for _ in range(2):
                            if isinstance(parsed_args, str):
                                try:
                                    parsed_args = json.loads(parsed_args) if parsed_args.strip() else {}
                                except Exception:
                                    break
                        args = parsed_args if isinstance(parsed_args, dict) else {"arguments": args}
                    elif not isinstance(args, dict):
                        args = {"arguments": args}
                    qname = _qualified_name(fn.get("name", ""), tc.get("namespace") or fn.get("namespace"))
                    sp.add_plain("<")
                    sp.add_special(DSML_TOKEN)
                    sp.add_plain(f' invoke name="{qname}">\n')
                    for pk_i, (pk, pv) in enumerate(args.items()):
                        if pk_i > 0:
                            sp.add_plain("\n")
                        is_str = isinstance(pv, str)
                        sp.add_plain("<")
                        sp.add_special(DSML_TOKEN)
                        sp.add_plain(f' parameter name="{pk}" string="{"true" if is_str else "false"}">')
                        sp.add_assistant_text(pv if is_str else _to_json(pv))
                        sp.add_plain("</")
                        sp.add_special(DSML_TOKEN)
                        sp.add_plain(" parameter>")
                    sp.add_plain("\n</")
                    sp.add_special(DSML_TOKEN)
                    sp.add_plain(" invoke>")
                sp.add_plain("\n</")
                sp.add_special(DSML_TOKEN)
                sp.add_plain(" calls>")
            if not m.get("wo_eos", False):
                sp.add_special(EOS_TOKEN)
        else:
            raise ValueError(f"Unknown role: {role}")

        # Transition tokens
        is_last = (idx == n_msgs - 1)
        if is_last or msgs[idx + 1]["role"] in ("assistant", "latest_reminder"):
            task = m.get("task")
            if task is not None:
                if task not in _TASK_SP_TOKENS:
                    raise ValueError(f"Invalid task: {task!r}")
                if task == "action":
                    sp.add_special(ASSISTANT_SP)
                    sp.add_special(THINK_START if thinking else THINK_END)
                sp.add_special(_TASK_SP_TOKENS[task])
            elif (role == "user" or (role == "system" and idx > 0)) and (add_generation_prompt or not is_last):
                sp.add_special(ASSISTANT_SP)
                if thinking and (not effective_drop or idx >= last_user):
                    sp.add_special(THINK_START)
                else:
                    sp.add_special(THINK_END)

    prompt_text, special_spans = sp.build()
    return prompt_text, special_spans, images, thinking


def encode_ds41_prompt(tok, prompt_text: str, special_spans):
    """Encode prompt_text where only `special_spans` are mapped to special token IDs."""
    raw = _unwrap_tok(tok)
    if hasattr(raw, "encode_special_spans"):
        return raw.encode_special_spans(prompt_text, special_spans)
    # Fallback for mock/legacy tokenizers without encode_special_spans
    out = []
    cursor = 0
    for s, e in special_spans:
        if s > cursor:
            out.extend(tok.encode(prompt_text[cursor:s], parse_special=False))
        out.extend(tok.encode(prompt_text[s:e], parse_special=True))
        cursor = e
    if cursor < len(prompt_text):
        out.extend(tok.encode(prompt_text[cursor:], parse_special=False))
    return out


def expand_ds41_image_tokens(ids, tok, encoded):
    """Expand each special <｜deepseek_image｜> (129264) token into `n_tokens` repeated image tokens."""
    counts = [e[1] if isinstance(e, (tuple, list)) else int(e) for e in encoded]
    raw = _unwrap_tok(tok)
    vocab = getattr(raw, "vocab", None) or {}
    if IMAGE_PLACEHOLDER in vocab:
        img_id = int(vocab[IMAGE_PLACEHOLDER])
    else:
        enc_img = tok.encode(IMAGE_PLACEHOLDER, parse_special=True)
        if not enc_img:
            raise ValueError("tokenizer does not define <｜deepseek_image｜>")
        img_id = int(enc_img[0])
    out = []
    k = 0
    for t in ids:
        if t == img_id:
            if k >= len(counts):
                raise ValueError("more image placeholders than images")
            out.extend([img_id] * counts[k])
            k += 1
        else:
            out.append(t)
    if k != len(counts):
        raise ValueError(f"image count mismatch: {k} placeholders, {len(counts)} images")
    return out


# ---- DSML parallel tool_calls parsing (batch + incremental SSE streaming) ----
_PARAM_RE = re.compile(
    r'<(?:｜DSML｜\s*parameter|dsml:parameter)\s+name="([^"]+)"\s+string="(true|false)"\s*>(.*?)</(?:｜DSML｜\s*parameter|dsml:parameter)>',
    re.DOTALL,
)
_INVOKE_RE = re.compile(
    r'<(?:｜DSML｜\s*invoke|dsml:invoke)\s+name="([^"]+)"\s*>(.*?)</(?:｜DSML｜\s*invoke|dsml:invoke)>',
    re.DOTALL,
)
_CALLS_OPEN_RE = re.compile(r"(?:\r?\n\r?\n)?<(?:｜DSML｜\s*calls|｜DSML｜function_calls|dsml:function_calls|dsml:calls)>")
_CALLS_CLOSE_RE = re.compile(r"</(?:｜DSML｜\s*calls|｜DSML｜function_calls|dsml:function_calls|dsml:calls)>")


def _parse_single_invoke(name: str, body: str) -> dict:
    """Parse one invoke body into server-compatible {'id': str, 'name': str, 'arguments': dict}."""
    args_dict = {}
    for pm in _PARAM_RE.finditer(body):
        key = pm.group(1)
        is_str = pm.group(2)
        val = pm.group(3)
        if is_str == "true":
            args_dict[key] = val
        else:
            stripped = val.strip()
            try:
                args_dict[key] = json.loads(stripped)
            except Exception:
                args_dict[key] = val
    ns, bare = _split_tool_name(name)
    out = {
        "id": "call_" + uuid.uuid4().hex[:12],
        "name": bare if ns is None else f"{ns}::{bare}",
        "arguments": args_dict,
    }
    return out


def parse_dsml_calls_block(block_body: str) -> list:
    """Parse all parallel <｜DSML｜ invoke> entries inside a calls block."""
    calls = []
    for m in _INVOKE_RE.finditer(block_body):
        calls.append(_parse_single_invoke(m.group(1), m.group(2)))
    return calls


def _holdback_len(buf: str, tags) -> int:
    best = 0
    for t in tags:
        lim = min(len(buf), len(t) - 1)
        for k in range(lim, best, -1):
            if buf.endswith(t[:k]):
                best = k
                break
    return best


_CONTENT_WATCH_TAGS = (
    "\n\n" + _DSML_CALLS_OPEN,
    "\r\n\r\n" + _DSML_CALLS_OPEN,
    _DSML_CALLS_OPEN,
    f"<{DSML_TOKEN}function_calls>",
    "<dsml:function_calls>",
    "<dsml:calls>",
)


class Ds41IncrementalOutputParser:
    """Incremental chunk-boundary-safe parser for DeepSeek-V4.1-Flash output.

    Emits the same event protocol as `chat_codec.IncrementalOutputParser`:
      - ('reasoning', str)
      - ('content', str)
      - ('tool_call', {'name': str, 'arguments': str})
    Each parallel `<｜DSML｜ invoke>...</｜DSML｜ invoke>` emits its `tool_call` event immediately
    upon closing tag arrival so SSE streaming delivers parallel tool calls incrementally.
    """

    def __init__(self, thinking: bool = False, declared_tools=None):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self._declared_tools = declared_tools or []

    def feed(self, text: str):
        if not text:
            return []
        self.buf += text
        return self._drain(final=False)

    def finish(self):
        return self._drain(final=True)

    def _drain(self, final: bool):
        ev = []
        while self.buf:
            if self.state == "reasoning":
                idx = self.buf.find(THINK_END)
                if idx >= 0:
                    if idx > 0:
                        ev.append(("reasoning", self.buf[:idx]))
                    self.buf = self.buf[idx + len(THINK_END):]
                    self.state = "content"
                    continue
                if not final:
                    hb = _holdback_len(self.buf, (THINK_END,))
                    emit = len(self.buf) - hb
                    if emit > 0:
                        ev.append(("reasoning", self.buf[:emit]))
                        self.buf = self.buf[emit:]
                    break
                ev.append(("reasoning", self.buf))
                self.buf = ""
                break

            if self.state == "content":
                m = _CALLS_OPEN_RE.search(self.buf)
                if m is not None:
                    before = self.buf[:m.start()]
                    if before:
                        ev.append(("content", before))
                    self.buf = self.buf[m.end():]
                    self.state = "tool_calls"
                    continue
                if not final:
                    hb = _holdback_len(self.buf, _CONTENT_WATCH_TAGS)
                    emit = len(self.buf) - hb
                    if emit > 0:
                        ev.append(("content", self.buf[:emit]))
                        self.buf = self.buf[emit:]
                    break
                ev.append(("content", self.buf))
                self.buf = ""
                break

            if self.state == "tool_calls":
                # Emit each completed <invoke>...</invoke> as soon as it arrives (parallel streaming!)
                m_inv = _INVOKE_RE.search(self.buf)
                m_cls = _CALLS_CLOSE_RE.search(self.buf)
                if m_inv is not None and (m_cls is None or m_inv.start() < m_cls.start()):
                    ev.append(("tool_call", _parse_single_invoke(m_inv.group(1), m_inv.group(2))))
                    self.buf = self.buf[m_inv.end():]
                    continue
                if m_cls is not None:
                    self.buf = self.buf[m_cls.end():]
                    self.state = "content"
                    continue
                if final:
                    # Flush any remaining complete invokes (already handled above); discard incomplete tail noise
                    self.buf = ""
                break
        return ev


def parse_ds41_completion_text(text: str, thinking: bool = True) -> dict:
    """Convenience non-streaming decoder returning {'reasoning_content', 'content', 'tool_calls'}."""
    cleaned = text
    if cleaned.endswith(EOS_TOKEN):
        cleaned = cleaned[:-len(EOS_TOKEN)]
    p = Ds41IncrementalOutputParser(thinking=thinking)
    evs = p.feed(cleaned) + p.finish()
    reasoning, content, calls = [], [], []
    for k, v in evs:
        if k == "reasoning":
            reasoning.append(v)
        elif k == "content":
            content.append(v)
        elif k == "tool_call":
            calls.append({
                "id": v.get("id") or f"call_{len(calls)}",
                "type": "function",
                "function": {"name": v["name"], "arguments": _to_json(v["arguments"])},
            })
    return {
        "reasoning_content": "".join(reasoning),
        "content": "".join(content),
        "tool_calls": calls,
    }
