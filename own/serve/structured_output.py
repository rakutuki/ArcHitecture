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
    retry = _parse_retry(raw.get("retry"))
    if t == "json_object":
        return {"type": "json_object", "retry": retry}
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
    if retry is None:
        retry = _parse_retry(js.get("retry"))
    return {"type": "json_schema", "name": name, "schema": schema, "strict": bool(js.get("strict", False)),
            "retry": retry}


def _parse_retry(v):
    if v is not None and not isinstance(v, bool):
        raise ValueError("response_format.retry must be a boolean")
    return v


def should_retry_structured(spec):
    """Retry (at most once) only for json_schema with strict:true / retry:true, or json_object with retry:true."""
    if not spec:
        return False
    t, retry = spec.get("type"), spec.get("retry")
    if t == "json_schema":
        return retry is True or (retry is None and spec.get("strict") is True)
    if t == "json_object":
        return retry is True
    return False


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
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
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


def _json_equal(a, b):
    """JSON equality that never conflates bool with int/float (Python: True == 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return False


def _type_ok(v, t):
    if t == "object":
        return isinstance(v, dict)
    if t == "array":
        return isinstance(v, list)
    if t == "string":
        return isinstance(v, str)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "null":
        return v is None
    return True                                  # unknown type keyword: do not reject


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_json_schema(value, schema, path="$"):
    """Small stdlib JSON-schema subset validator. Returns a list of error strings (empty = valid)."""
    if not isinstance(schema, dict) or not schema:
        return []
    errs = []
    t = schema.get("type")
    if isinstance(t, str):
        t = [t]
    if isinstance(t, list) and t and not any(_type_ok(value, x) for x in t if isinstance(x, str)):
        errs.append("%s: expected type %s" % (path, "|".join(str(x) for x in t)))
        return errs
    enum = schema.get("enum")
    if isinstance(enum, list) and not any(_json_equal(value, e) for e in enum):
        errs.append("%s: value not in enum" % path)
    if "const" in schema and not _json_equal(value, schema["const"]):
        errs.append("%s: value does not match const" % path)
    if isinstance(value, dict):
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        req = schema.get("required")
        if isinstance(req, list):
            for k in req:
                if k not in value:
                    errs.append("%s: missing required key %r" % (path, k))
        for k, sub in props.items():
            if k in value:
                errs.extend(validate_json_schema(value[k], sub, "%s.%s" % (path, k)))
        if schema.get("additionalProperties") is False:
            for k in value:
                if k not in props:
                    errs.append("%s: additional property %r not allowed" % (path, k))
    elif isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, v in enumerate(value):
                errs.extend(validate_json_schema(v, items, "%s[%d]" % (path, i)))
        mn, mx = schema.get("minItems"), schema.get("maxItems")
        if _is_num(mn) and len(value) < mn:
            errs.append("%s: fewer than minItems %s" % (path, mn))
        if _is_num(mx) and len(value) > mx:
            errs.append("%s: more than maxItems %s" % (path, mx))
    elif isinstance(value, str):
        mn, mx = schema.get("minLength"), schema.get("maxLength")
        if _is_num(mn) and len(value) < mn:
            errs.append("%s: shorter than minLength %s" % (path, mn))
        if _is_num(mx) and len(value) > mx:
            errs.append("%s: longer than maxLength %s" % (path, mx))
    elif _is_num(value):
        mn, mx = schema.get("minimum"), schema.get("maximum")
        if _is_num(mn) and value < mn:
            errs.append("%s: less than minimum %s" % (path, mn))
        if _is_num(mx) and value > mx:
            errs.append("%s: greater than maximum %s" % (path, mx))
    return errs


SYNTAX_ERROR = "output is not valid JSON"


def validate_structured_content(text, spec):
    """-> (content, ok, errors). Syntax failure keeps `text` unchanged."""
    cand, ok = normalize_json_content(text)
    if not ok:
        return text, False, [SYNTAX_ERROR]
    parsed = json.loads(cand)
    if spec["type"] == "json_object":
        if not isinstance(parsed, dict):
            return cand, False, ["expected JSON object"]
    elif spec["type"] == "json_schema":
        errs = validate_json_schema(parsed, spec.get("schema"))
        if errs:
            return cand, False, errs
    return cand, True, []


def build_retry_messages(messages, previous_content, errors, spec):
    """Non-destructive: original messages + the failed assistant reply + a corrective user turn."""
    errs = [str(e) for e in (errors or [])][:5]
    note = "Your previous reply was not acceptable"
    if errs:
        note += ": " + "; ".join(errs)
    note += ". Reply again with ONLY the corrected valid JSON, with no markdown fences and no extra text."
    return list(messages) + [{"role": "assistant", "content": previous_content or ""},
                             {"role": "user", "content": note}]
