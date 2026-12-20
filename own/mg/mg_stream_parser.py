# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Muse Glimmer 1.5 chunk-safe streaming parser for self/commentary/user channels and <atem:function_calls> tools."""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_CTRL_START = "<|start|>"
_CTRL_MESSAGE = "<|message|>"
_CTRL_EOM = "<|eom|>"
_CTRL_EOT = "<|eot|>"
_CTRL_EOS = "<|end_of_text|>"
_STOP_TOKENS = (_CTRL_EOM, _CTRL_EOT, _CTRL_EOS, _CTRL_START)

_ATEM_BLOCK_RE = re.compile(r"<atem:function_calls>(.*?)</atem:function_calls>", re.DOTALL)
_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.DOTALL)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.DOTALL)


@dataclass
class MgToolCall:
    """OpenAI-compatible tool call object."""

    id: str
    name: str
    arguments: str  # JSON-encoded object string
    arguments_dict: Dict[str, Any] = field(default_factory=dict)

    def to_openai_dict(self, index: Optional[int] = None) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }
        if index is not None:
            d["index"] = index
        return d


@dataclass
class MgStreamEvent:
    """Incremental event emitted by `MgStreamParser.feed()` / `finish()`."""

    kind: str  # "reasoning" | "content" | "commentary" | "tool_call" | "turn_end"
    text: str = ""
    recipient: str = ""
    tool_call: Optional[MgToolCall] = None
    index: int = 0


@dataclass
class MgParsedTurn:
    """Complete parsed assistant turn."""

    reasoning_content: str = ""
    commentary: str = ""
    content: str = ""
    tool_calls: List[MgToolCall] = field(default_factory=list)
    finish_reason: str = "stop"  # "stop" | "tool_calls" | "length"


def _coerce_param_value(raw: str, prop_schema: Optional[Mapping[str, Any]] = None) -> Any:
    """Convert an <atem:parameter> payload to JSON-typed value using schema when provided."""
    expected_type = prop_schema.get("type") if isinstance(prop_schema, Mapping) else None
    if isinstance(expected_type, list):
        non_null = [t for t in expected_type if t != "null"]
        expected_type = non_null[0] if non_null else None

    stripped = raw.strip()
    if expected_type == "string":
        # Official template contract: spaces for string values are NOT stripped.
        return raw
    if expected_type == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
        return raw
    if expected_type == "integer":
        try:
            return int(stripped)
        except ValueError:
            return raw
    if expected_type == "number":
        try:
            v = float(stripped)
            return int(v) if v.is_integer() and "." not in stripped and "e" not in stripped.lower() else v
        except ValueError:
            return raw
    if expected_type in ("array", "object"):
        try:
            return json.loads(stripped)
        except Exception:
            return raw

    # No explicit schema: parse JSON arrays/objects/booleans/null cleanly; preserve raw strings otherwise.
    if stripped == "null":
        return None
    if stripped == "true":
        return True
    if stripped == "false":
        return False
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except Exception:
            return raw
    return raw


def _build_schema_index(
    tools: Optional[Sequence[Mapping[str, Any]]],
) -> Dict[str, Mapping[str, Mapping[str, Any]]]:
    idx: Dict[str, Mapping[str, Mapping[str, Any]]] = {}
    if not tools:
        return idx
    for tool in tools:
        if tool.get("type") == "namespace":
            ns = str(tool.get("name", ""))
            for m in tool.get("tools") or ():
                mfn = m.get("function", m)
                full = f"{ns}.{mfn.get('name', '')}"
                props = (mfn.get("parameters") or {}).get("properties")
                if isinstance(props, Mapping):
                    idx[full] = props
        else:
            fn = tool.get("function", tool)
            name = str(fn.get("name", ""))
            props = (fn.get("parameters") or {}).get("properties")
            if isinstance(props, Mapping):
                idx[name] = props
    return idx


def parse_atem_function_calls(
    body: str,
    *,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    id_prefix: str = "call_mg_",
    start_index: int = 0,
) -> List[MgToolCall]:
    """Extract all `<atem:function_calls>` blocks from an assistant message body."""
    schema_idx = _build_schema_index(tools)
    calls: List[MgToolCall] = []
    idx = start_index

    for bmatch in _ATEM_BLOCK_RE.finditer(body):
        block = bmatch.group(1)
        for imatch in _ATEM_INVOKE_RE.finditer(block):
            fn_name = html.unescape(imatch.group(1).strip())
            inner = imatch.group(2)
            props = schema_idx.get(fn_name, {})
            args_dict: Dict[str, Any] = {}
            for pmatch in _ATEM_PARAM_RE.finditer(inner):
                pname = html.unescape(pmatch.group(1))
                pval_raw = pmatch.group(2)
                args_dict[pname] = _coerce_param_value(pval_raw, props.get(pname))
            args_json = json.dumps(args_dict, ensure_ascii=False)
            calls.append(
                MgToolCall(
                    id=f"{id_prefix}{idx}",
                    name=fn_name,
                    arguments=args_json,
                    arguments_dict=args_dict,
                )
            )
            idx += 1

    # Fallback: raw JSON tool call if model emitted {"name": ..., "arguments": ...} inside a tool recipient
    if not calls:
        s = body.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    args_obj = obj.get("arguments", {})
                    if isinstance(args_obj, str):
                        args_obj = json.loads(args_obj)
                    if isinstance(args_obj, dict):
                        calls.append(
                            MgToolCall(
                                id=f"{id_prefix}{idx}",
                                name=obj["name"],
                                arguments=json.dumps(args_obj, ensure_ascii=False),
                                arguments_dict=args_obj,
                            )
                        )
            except Exception:
                pass
    return calls


def _extract_recipient(header_text: str) -> str:
    """Parse header like ` to=self`, `assistant to=user`, `assistant to=get_weather`."""
    h = header_text.strip()
    m = re.search(r"\bto=([^\s<>]+)", h)
    if m:
        return m.group(1).strip()
    if h in ("self", "commentary", "user"):
        return h
    return "user"


def _longest_ctrl_prefix_suffix(buf: str) -> int:
    """Return length of the longest suffix of `buf` that is a proper prefix of any control token."""
    max_len = 0
    for tok in (_CTRL_START, _CTRL_MESSAGE, _CTRL_EOM, _CTRL_EOT, _CTRL_EOS):
        lim = min(len(buf), len(tok) - 1)
        for k in range(lim, 0, -1):
            if buf.endswith(tok[:k]):
                if k > max_len:
                    max_len = k
                break
    return max_len


class MgStreamParser:
    """Chunk-boundary-safe streaming parser for Muse Glimmer 1.5 assistant output.

    Assumes the prompt ended with `<|start|>assistant`, so the first emitted tokens form
    ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`.
    Also accepts a full `<|start|>assistant ...` prefix seamlessly.
    """

    def __init__(
        self,
        *,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        id_prefix: str = "call_mg_",
    ) -> None:
        self._tools = list(tools) if tools else None
        self._id_prefix = id_prefix
        self._state = "HEADER"  # "HEADER" | "BODY" | "DONE"
        self._buf = ""
        self._recipient = "user"
        self._tool_body_buf = ""
        self._tool_index = 0
        self._saw_eot = False
        self._reasoning_parts: List[str] = []
        self._commentary_parts: List[str] = []
        self._content_parts: List[str] = []
        self._tool_calls: List[MgToolCall] = []

    def _is_tool_recipient(self, recipient: str) -> bool:
        return recipient not in ("self", "commentary", "user")

    def _emit_body_text(self, text: str, events: List[MgStreamEvent]) -> None:
        if not text:
            return
        if self._recipient == "self":
            self._reasoning_parts.append(text)
            events.append(MgStreamEvent(kind="reasoning", text=text, recipient="self"))
        elif self._recipient == "commentary":
            self._commentary_parts.append(text)
            events.append(MgStreamEvent(kind="commentary", text=text, recipient="commentary"))
        elif self._recipient == "user":
            self._content_parts.append(text)
            events.append(MgStreamEvent(kind="content", text=text, recipient="user"))
        else:
            self._tool_body_buf += text

    def _finalize_tool_message(self, events: List[MgStreamEvent]) -> None:
        if not self._is_tool_recipient(self._recipient):
            return
        body = self._tool_body_buf
        self._tool_body_buf = ""
        if not body.strip():
            return
        extracted = parse_atem_function_calls(
            body,
            tools=self._tools,
            id_prefix=self._id_prefix,
            start_index=self._tool_index,
        )
        if not extracted and self._recipient and self._recipient != "tool":
            # Synthesize empty-arg call only if body explicitly contained invoke tag
            if "<atem:invoke" in body:
                tc = MgToolCall(
                    id=f"{self._id_prefix}{self._tool_index}",
                    name=self._recipient,
                    arguments="{}",
                    arguments_dict={},
                )
                extracted = [tc]
        for tc in extracted:
            idx = self._tool_index
            self._tool_index += 1
            self._tool_calls.append(tc)
            events.append(MgStreamEvent(kind="tool_call", recipient=self._recipient, tool_call=tc, index=idx))

    def feed(self, chunk: str) -> List[MgStreamEvent]:
        if not chunk or self._state == "DONE":
            return []
        self._buf += chunk
        events: List[MgStreamEvent] = []

        while self._buf and self._state != "DONE":
            if self._state == "HEADER":
                # Strip optional leading <|start|>
                if self._buf.startswith(_CTRL_START):
                    self._buf = self._buf[len(_CTRL_START) :]
                    continue
                # Stop immediately if EOT/EOS appears in header
                eot_pos = -1
                for st in (_CTRL_EOT, _CTRL_EOS):
                    p = self._buf.find(st)
                    if p != -1 and (eot_pos == -1 or p < eot_pos):
                        eot_pos = p
                msg_pos = self._buf.find(_CTRL_MESSAGE)
                if eot_pos != -1 and (msg_pos == -1 or eot_pos < msg_pos):
                    self._saw_eot = True
                    self._buf = ""
                    self._state = "DONE"
                    events.append(MgStreamEvent(kind="turn_end"))
                    break
                if msg_pos != -1:
                    hdr = self._buf[:msg_pos]
                    self._recipient = _extract_recipient(hdr)
                    self._buf = self._buf[msg_pos + len(_CTRL_MESSAGE) :]
                    self._state = "BODY"
                    continue
                # Safeguard: if buffer grows large without <|message|> and doesn't look like header, treat as plain user text
                if len(self._buf) > 96 and "to=" not in self._buf and "<|" not in self._buf:
                    self._recipient = "user"
                    self._state = "BODY"
                    continue
                break

            if self._state == "BODY":
                # Find earliest control token in body
                hit_pos = -1
                hit_tok = ""
                for tok in _STOP_TOKENS:
                    p = self._buf.find(tok)
                    if p != -1 and (hit_pos == -1 or p < hit_pos):
                        hit_pos = p
                        hit_tok = tok
                if hit_pos != -1:
                    if hit_pos > 0:
                        self._emit_body_text(self._buf[:hit_pos], events)
                    self._buf = self._buf[hit_pos + len(hit_tok) :]
                    self._finalize_tool_message(events)
                    if hit_tok in (_CTRL_EOT, _CTRL_EOS):
                        self._saw_eot = True
                        self._state = "DONE"
                        events.append(MgStreamEvent(kind="turn_end"))
                        break
                    # <|eom|> or <|start|> begins next assistant message header
                    self._state = "HEADER"
                    continue

                # Hold back any suffix that might be the start of a control token across chunks
                hold = _longest_ctrl_prefix_suffix(self._buf)
                safe_len = len(self._buf) - hold
                if safe_len > 0:
                    self._emit_body_text(self._buf[:safe_len], events)
                    self._buf = self._buf[safe_len:]
                break

        return events

    def finish(self, hit_length_limit: bool = False) -> Tuple[List[MgStreamEvent], MgParsedTurn]:
        events: List[MgStreamEvent] = []
        if self._state == "BODY" and self._buf:
            self._emit_body_text(self._buf, events)
            self._buf = ""
        self._finalize_tool_message(events)
        self._state = "DONE"

        content = "".join(self._content_parts)
        # Safety extraction if model emitted <atem:function_calls> inside user/commentary channel
        if not self._tool_calls and "<atem:function_calls>" in content:
            extra = parse_atem_function_calls(
                content, tools=self._tools, id_prefix=self._id_prefix, start_index=self._tool_index
            )
            for tc in extra:
                idx = self._tool_index
                self._tool_index += 1
                self._tool_calls.append(tc)
                events.append(MgStreamEvent(kind="tool_call", recipient=tc.name, tool_call=tc, index=idx))
            content = _ATEM_BLOCK_RE.sub("", content).strip()

        if self._tool_calls:
            finish_reason = "tool_calls"
        elif hit_length_limit and not self._saw_eot:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        turn = MgParsedTurn(
            reasoning_content="".join(self._reasoning_parts),
            commentary="".join(self._commentary_parts),
            content=content,
            tool_calls=list(self._tool_calls),
            finish_reason=finish_reason,
        )
        return events, turn


def parse_mg_assistant_output(
    text: str,
    *,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    hit_length_limit: bool = False,
) -> MgParsedTurn:
    """Parse a full Muse Glimmer 1.5 assistant output string in one shot."""
    parser = MgStreamParser(tools=tools)
    parser.feed(text)
    _, turn = parser.finish(hit_length_limit=hit_length_limit)
    return turn
