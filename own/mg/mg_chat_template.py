# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Muse Glimmer 1.5 official chat template renderer (pure Python stdlib).

Exact match to the primary GGUF metadata `tokenizer.chat_template` in
`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, with ArcHitecture-MG safety defaults:
  - `reasoning_effort` = low (8) / medium (32, default) / high (256) / xhigh (512).
  - Official recommended sampling defaults: T=1.0, top_p=0.95, top_k=64.
  - Control-sequence sanitization (`<|` -> `< |`, `<image>` -> `< image>`, `<video>` -> `< video>`).
  - OpenAI-compatible `tools` (standard functions + namespace tools) rendered in `<atem:function_calls>`.
  - Multimodal image parts (`image` / `input_image` / `image_url`) mapped positionally to `<|patch|>`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REASONING_EFFORT_MAP: Dict[str, int] = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}

# ArcHitecture-MG defaults to `medium` (32) to prevent xhigh (512) latency runaway
DEFAULT_MG_REASONING_EFFORT = "medium"

# Official Muse Glimmer 1.5 recommended sampling parameters (from GGUF metadata)
DEFAULT_MG_SAMPLING: Dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
}

DEFAULT_CUTOFF_DATE = "2026-02-28"


@dataclass
class RenderedMgPrompt:
    """Output of `render_mg_chat_prompt`."""

    text: str
    reasoning_effort: str
    reasoning_strength: int
    image_sources: List[str] = field(default_factory=list)
    video_sources: List[str] = field(default_factory=list)
    tool_names: List[str] = field(default_factory=list)


def _tojson(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(", ", ": "))


def _esc(value: Any) -> str:
    s = str(value)
    return (
        s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


def _esc_header(value: Any) -> str:
    return _esc(value).replace("\r", " ").replace("\n", " ")


def _esc_attr(value: Any) -> str:
    return (
        _esc_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _extract_media_source(part: Mapping[str, Any], kind: str) -> str:
    if kind == "image":
        iu = part.get("image_url")
        if isinstance(iu, Mapping):
            return str(iu.get("url", ""))
        if isinstance(iu, str):
            return iu
        for k in ("url", "path", "image"):
            if part.get(k):
                return str(part[k])
        return ""
    vu = part.get("video_url")
    if isinstance(vu, Mapping):
        return str(vu.get("url", ""))
    if isinstance(vu, str):
        return vu
    for k in ("url", "path", "video"):
        if part.get(k):
            return str(part[k])
    return ""


def _render_content(
    content: Any,
    image_sources: Optional[List[str]] = None,
    video_sources: Optional[List[str]] = None,
) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return _esc(content)
    parts: List[str] = []
    for part in content:
        if not isinstance(part, Mapping):
            parts.append(_esc(part))
            continue
        ptype = str(part.get("type", ""))
        if ptype in ("image", "input_image", "image_url"):
            parts.append("<|patch|>")
            if image_sources is not None:
                image_sources.append(_extract_media_source(part, "image"))
        elif ptype in ("video", "input_video", "video_url"):
            parts.append("<|video|>")
            if video_sources is not None:
                video_sources.append(_extract_media_source(part, "video"))
        elif ptype in ("text", "input_text", "output_text"):
            parts.append(_esc(part.get("text", "")))
    return "".join(parts)


def _render_atem(tc: Mapping[str, Any]) -> str:
    fn = tc.get("function", tc)
    name = str(fn.get("name", ""))
    raw_args = fn.get("arguments", {})
    if isinstance(raw_args, str):
        raw_args = raw_args.strip()
        if not raw_args:
            args: Mapping[str, Any] = {}
        else:
            parsed = json.loads(raw_args)
            if not isinstance(parsed, Mapping):
                raise ValueError("tool_call.function.arguments must deserialize to a JSON object")
            args = parsed
    elif isinstance(raw_args, Mapping):
        args = raw_args
    else:
        raise ValueError("tool_call.function.arguments must be a dict or JSON object string")

    out = [f'<atem:function_calls>\n<atem:invoke name="{_esc_attr(name)}">\n']
    for k, v in args.items():
        out.append(f'<atem:parameter name="{_esc_attr(k)}">')
        if isinstance(v, bool):
            out.append("true" if v else "false")
        elif v is None:
            out.append("null")
        elif isinstance(v, (Mapping, list, tuple)):
            out.append(_esc(_tojson(v)))
        else:
            out.append(_esc(v))
        out.append("</atem:parameter>\n")
    out.append("</atem:invoke>\n</atem:function_calls>")
    return "".join(out)


def _fn_line(name: str, fn: Mapping[str, Any], deferred: bool, deferred_render_mode: str) -> str:
    desc = str(fn.get("description") or "")
    p = fn.get("parameters") if fn.get("parameters") is not None else {}
    if deferred:
        if deferred_render_mode == "tool_name_only":
            desc_s = "[deferred: use tool_search to load full schema]"
        else:
            desc_s = f"{desc} [deferred: use tool_search to load full schema]"
        return f'\n{{"name": {_esc(_tojson(name))}, "description": {_esc(_tojson(desc_s))}, "defer_loading": true}}'

    if isinstance(p, Mapping) and len(p) == 0:
        p_str = '{"type": "object", "properties": {}, "additionalProperties": false}'
    elif isinstance(p, Mapping) and "additionalProperties" not in p:
        p_str = _tojson(p)[:-1] + ', "additionalProperties": false}'
    else:
        p_str = _tojson(p)
    return f'\n{{"name": {_esc(_tojson(name))}, "description": {_esc(_tojson(desc))}, "parameters": {_esc(p_str)}}}'


def _render_tool_defs(tools: Sequence[Mapping[str, Any]], deferred_render_mode: str) -> Tuple[str, List[str]]:
    header = (
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
        '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
        '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n'
        "...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
    )
    meta_parts: List[str] = []
    fn_parts: List[str] = []
    tool_names: List[str] = []
    loose = False

    for tool in tools:
        if tool.get("type") == "namespace":
            ns_name = str(tool.get("name", ""))
            ns_deferred = bool(tool.get("defer_loading"))
            ns_desc = str(tool.get("description") or "")
            members = tool.get("tools") or []
            has_t = False
            has_f = False
            for m in members:
                mfn = m.get("function", m)
                d = mfn.get("defer_loading")
                has_t = has_t or (d is not False)
                has_f = has_f or (d is False)
            if ns_deferred:
                if deferred_render_mode == "tool_name_only":
                    ns_desc = "[deferred: use tool_search to load descriptions and schemas]"
                else:
                    ns_desc = (f"{ns_desc} " if ns_desc else "") + "[deferred: use tool_search to discover functions]"
            suffix = ', "has_deferred_functions": true}' if ns_deferred else "}"
            meta_parts.append(f'\n{{"name": {_esc(_tojson(ns_name))}, "description": {_esc(_tojson(ns_desc))}{suffix}')
            for m in members:
                mfn = m.get("function", m)
                full_name = f"{ns_name}.{mfn.get('name', '')}"
                tool_names.append(full_name)
                eager = has_t and has_f and (mfn.get("defer_loading") is False)
                if not ns_deferred or eager or deferred_render_mode == "tool_name_only":
                    is_def = (not eager) if ns_deferred else bool(mfn.get("defer_loading"))
                    fn_parts.append(_fn_line(full_name, mfn, is_def, deferred_render_mode))
        else:
            fn = tool.get("function", tool)
            fn_name = str(fn.get("name", ""))
            tool_names.append(fn_name)
            if not loose:
                meta_parts.append('\n{"name": "", "description": ""}')
                loose = True
            fn_parts.append(_fn_line(fn_name, fn, bool(fn.get("defer_loading")), deferred_render_mode))

    examples = (
        "\n\n"
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
        '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
        '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n'
        '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
    )
    rendered = header + "// Tool metadata" + "".join(meta_parts) + "\n// Function schemas" + "".join(fn_parts) + examples
    return rendered.strip(), tool_names


def _render_valid_recipients(tools: Optional[Sequence[Mapping[str, Any]]]) -> str:
    recipients = ['"self"', '"commentary"']
    lines = [
        "Use the appropriate recipient for each message:\n\n",
        '- "self": private reasoning and tool planning.\n',
        '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n',
    ]
    if tools:
        first: Optional[str] = None
        names: List[str] = []
        for tool in tools:
            if tool.get("type") == "namespace":
                names.append(f"{tool.get('name', '')}.*")
            elif first is None:
                fn = tool.get("function", tool)
                first = str(fn.get("name", ""))
                names.append(f"[func_name] (e.g., {first})")
        for nm in sorted(set(names)):
            recipients.append(f'"{_esc_header(nm)}"')
        lines.append('- "tool" or "[tool name]": the name of the tool to call.\n')
    recipients.append('"user"')
    lines.append(
        '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n'
    )
    lines.append("\n# Valid recipients: " + ", ".join(recipients) + ".")
    return "".join(lines).strip()


def render_mg_chat_prompt(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    reasoning_effort: Optional[str] = None,
    add_generation_prompt: bool = True,
    response_format: Optional[Mapping[str, Any]] = None,
    cutoff_date: str = DEFAULT_CUTOFF_DATE,
    current_date: Optional[str] = None,
    deferred_render_mode: str = "tool_name_and_description",
    bos_token: str = "<|begin_of_text|>",
) -> RenderedMgPrompt:
    """Render OpenAI-format messages into Muse Glimmer 1.5 exact wire prompt text."""
    eff = (reasoning_effort or DEFAULT_MG_REASONING_EFFORT).strip().lower()
    if eff not in REASONING_EFFORT_MAP:
        raise ValueError(
            f"Unsupported reasoning_effort: {reasoning_effort!r}. Expected one of: low, medium, high, xhigh."
        )
    strength = REASONING_EFFORT_MAP[eff]

    image_sources: List[str] = []
    video_sources: List[str] = []
    tool_names: List[str] = []

    instructions: Optional[str] = None
    rest = list(messages)
    if rest and rest[0].get("role") in ("system", "developer"):
        raw_inst = _render_content(rest[0].get("content"), image_sources, video_sources)
        instructions = (
            raw_inst.replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
        )
        rest = rest[1:]

    sys_parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        f"Knowledge cutoff: {cutoff_date}.",
    ]
    if current_date:
        sys_parts.append(f"Current date: {current_date}.")
    if instructions:
        sys_parts.append(instructions)
    if tools:
        td_text, tool_names = _render_tool_defs(tools, deferred_render_mode)
        sys_parts.append(td_text)
    if (
        isinstance(response_format, Mapping)
        and response_format.get("type") == "json_schema"
        and isinstance(response_format.get("json_schema"), Mapping)
        and isinstance(response_format["json_schema"].get("schema"), Mapping)
    ):
        schema_json = _esc(_tojson(response_format["json_schema"]["schema"]))
        sys_parts.append(
            "In your final response to the user's latest message the output must adhere to the following json schema: "
            + schema_json
        )
    if "reasoning strength:" not in (instructions or "").lower():
        sys_parts.append(f"Reasoning strength: {strength}.")
    sys_parts.append(_render_valid_recipients(tools))

    out: List[str] = [bos_token, "<|start|>system<|message|>", "\n\n".join(sys_parts), "<|eot|>"]

    n_rest = len(rest)
    for idx, msg in enumerate(rest):
        role = str(msg.get("role", ""))
        end_token = "<|eom|>" if (idx + 1 < n_rest and rest[idx + 1].get("role") == role) else "<|eot|>"

        if role in ("system", "developer"):
            out.append(f"<|start|>{role}<|message|>")
            out.append(_render_content(msg.get("content"), image_sources, video_sources))
            out.append("<|eot|>")
        elif role == "user":
            out.append("<|start|>user<|message|>")
            if msg.get("render_timestamp") and msg.get("timestamp"):
                ts = msg["timestamp"]
                if isinstance(ts, str):
                    out.append(f"[{_esc_header(ts)}] ")
                elif isinstance(ts, datetime):
                    out.append(f"[{ts.strftime('%a %Y-%m-%d %H:%M %Z').strip()}] ")
            out.append(_render_content(msg.get("content"), image_sources, video_sources))
            out.append("<|eot|>")
        elif role == "tool":
            tname = msg.get("name")
            if not tname:
                tcid = msg.get("tool_call_id")
                found = str(tcid) if tcid else ""
                for m in messages:
                    for tc in m.get("tool_calls") or ():
                        if tcid is not None and tc.get("id") == tcid:
                            fn = tc.get("function", tc)
                            found = str(fn.get("name", found))
                tname = found
            if not tname:
                raise ValueError("tool message has no name and no matching tool_call_id")
            out.append(f'<|start|>tool {_esc_header(tname)}<|message|><tool_output name="{_esc_attr(tname)}">\n')
            out.append(_render_content(msg.get("content"), image_sources, video_sources))
            out.append("\n</tool_output><|eot|>")
        elif role == "assistant":
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning:
                out.append(f"<|start|>assistant to=self<|message|>{_esc(reasoning)}<|eom|>")
            body = _render_content(msg.get("content"), image_sources, video_sources)
            tcs = msg.get("tool_calls")
            if tcs:
                if body:
                    out.append(f"<|start|>assistant to=commentary<|message|>{body}<|eom|>")
                for t_i, tc in enumerate(tcs):
                    fn = tc.get("function", tc)
                    out.append(f"<|start|>assistant to={_esc_header(fn.get('name', ''))}<|message|>")
                    out.append(_render_atem(tc))
                    out.append(end_token if (t_i + 1 == len(tcs)) else "<|eom|>")
            elif body or not reasoning:
                recipient = str(msg.get("recipient") or "user")
                if recipient == "user":
                    end_turn = True
                elif recipient in ("self", "commentary"):
                    end_turn = False
                elif msg.get("end_turn") is not None:
                    end_turn = bool(msg["end_turn"])
                else:
                    end_turn = False
                out.append(f"<|start|>assistant to={_esc_header(recipient)}<|message|>{body}")
                out.append("<|eot|>" if end_turn else "<|eom|>")

    if add_generation_prompt:
        out.append("<|start|>assistant")

    return RenderedMgPrompt(
        text="".join(out),
        reasoning_effort=eff,
        reasoning_strength=strength,
        image_sources=image_sources,
        video_sources=video_sources,
        tool_names=tool_names,
    )
