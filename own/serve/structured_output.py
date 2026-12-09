# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""OpenAI `response_format` (json_object / json_schema) helpers. Prompt-contract based; stdlib only.

When `response_format` is omitted or {"type": "text"}, nothing here touches the request (zero overhead)."""
import json
import re

_TYPES = ("text", "json_object", "json_schema")
_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\r?\n(.*?)\r?\n?```$", re.S)


def parse_response_format(raw):
    """None / {"type":"text"} -> None; otherwise a normalized spec dict. Raises ValueError on malformed input."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("response_format must be an object")
    t = raw.get("type")
    if not isinstance(t, str) or t not in _TYPES:
        raise ValueError('response_format.type must be one of "text", "json_object", "json_schema"')
    if t == "text":
        return None
    if t == "json_object":
        return {"type": "json_object"}
    js = raw.get("json_schema")
    if not isinstance(js, dict):
        raise ValueError("response_format.json_schema must be an object")
    name = js.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("response_format.json_schema.name must be a non-empty string")
    schema = js.get("schema")
    if schema is not None:
        if not isinstance(schema, dict):
            raise ValueError("response_format.json_schema.schema must be an object")
        try:
            json.dumps(schema, ensure_ascii=False)
        except (TypeError, ValueError) as e:
            raise ValueError("response_format.json_schema.schema is not JSON-serializable: %s" % e)
    return {"type": "json_schema", "name": name, "schema": schema, "strict": bool(js.get("strict", False))}


def _contract(spec):
    if spec["type"] == "json_object":
        return ("Respond with ONLY a single valid JSON object. Do not use markdown code fences and do not add "
                "any prose before or after the JSON.")
    schema = spec.get("schema")
    s = "Respond with ONLY valid JSON conforming strictly to the JSON schema named %r" % spec["name"]
    if schema is not None:
        s += ": " + json.dumps(schema, ensure_ascii=False)
    return s + ". Do not use markdown code fences and do not add any prose before or after the JSON."


def apply_response_format_messages(messages, spec):
    """Return a shallow copy of `messages` with the JSON contract added to the first system message
    (or a new leading system message). Never mutates the caller's list or dicts."""
    out = list(messages)
    if spec is None:
        return out
    text = _contract(spec)
    for i, m in enumerate(out):
        if isinstance(m, dict) and m.get("role") == "system":
            nm = dict(m)
            c = m.get("content")
            if isinstance(c, str):
                nm["content"] = (c + "\n\n" + text) if c else text
            elif isinstance(c, list):
                nm["content"] = list(c) + [{"type": "text", "text": text}]
            else:
                nm["content"] = text
            out[i] = nm
            return out
    return [{"role": "system", "content": text}] + out


def normalize_json_content(text):
    """Extract valid JSON from model output. Returns (content, ok); on failure returns (text, False) unchanged."""
    if not isinstance(text, str):
        return text, False
    cand = text.strip()
    m = _FENCE.match(cand)
    if m:
        cand = m.group(1).strip()
    try:
        json.loads(cand)
        return cand, True
    except ValueError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(cand):
        if ch in "{[":
            try:
                _, end = dec.raw_decode(cand, i)
            except ValueError:
                continue
            return cand[i:end], True
    return text, False
