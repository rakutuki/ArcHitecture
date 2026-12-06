# Origin: own (ArcHitecture)
"""smoke_api_vision.py - Hermes Agent 互換 :8080 API & Vision 自動スモーク回帰テスト（標準ライブラリのみ、30 秒以内完走）。

使い方:
  python own/harness/smoke_api_vision.py --self-test
  python own/harness/smoke_api_vision.py --url http://127.0.0.1:8080 --json-out results/smoke.json
"""
import argparse
import http.server
import json
import sys
import threading
import time
import urllib.error
import urllib.request

# 最小 1x1 透過 PNG（Base64）
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _http_get_json(url, timeout):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", "replace"))


def _http_post_json(url, payload, timeout):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", "replace"))


def _http_post_sse(url, payload, timeout):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = 0
    saw_done = False
    saw_usage = False
    saw_text = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                saw_done = True
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            chunks += 1
            if obj.get("usage"):
                saw_usage = True
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    saw_text = True
    return status, {"chunks": chunks, "saw_done": saw_done, "saw_usage": saw_usage, "saw_text": saw_text}


def run_smoke(base_url, model="default", timeout=25.0, skip_vision=False):
    base = base_url.rstrip("/")
    t_start = time.time()
    steps = []

    def record(name, ok, detail):
        steps.append({"step": name, "ok": bool(ok), "detail": detail})

    # Step 1: /health & /metrics
    try:
        st_h, h = _http_get_json(base + "/health", timeout)
        st_m, m = _http_get_json(base + "/metrics", timeout)
        ok = (
            st_h == 200
            and h.get("loaded") is True
            and st_m == 200
            and "engine" in m
            and "totals" in m
            and m.get("engine_failure") is None
        )
        record(
            "health_metrics",
            ok,
            {"health_status": st_h, "loaded": h.get("loaded"), "metrics_status": st_m, "engine_failure": m.get("engine_failure")},
        )
    except Exception as e:
        record("health_metrics", False, {"error": str(e)})

    # Step 2: Chat Completions SSE Streaming
    try:
        payload = {
            "model": model,
            "stream": True,
            "temperature": 0,
            "max_tokens": 8,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "Reply with OK only."}],
        }
        st, info = _http_post_sse(base + "/v1/chat/completions", payload, timeout)
        ok = st == 200 and info["saw_done"] and info["chunks"] >= 1 and info["saw_text"]
        record("chat_stream", ok, {"status": st, **info})
    except Exception as e:
        record("chat_stream", False, {"error": str(e)})

    # Step 3: Tool Calling
    try:
        payload = {
            "model": model,
            "stream": False,
            "temperature": 0,
            "max_tokens": 256,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "add_numbers",
                        "description": "Add two integers",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "messages": [{"role": "user", "content": "Use add_numbers to add 2 and 3."}],
        }
        st, resp = _http_post_json(base + "/v1/chat/completions", payload, timeout)
        choices = resp.get("choices") or []
        msg = (choices[0].get("message") if choices else None) or {}
        tool_calls = msg.get("tool_calls") or []
        valid_struct = isinstance(msg, dict) and (len(tool_calls) > 0 or isinstance(msg.get("content"), str))
        if tool_calls:
            fn = (tool_calls[0].get("function") or {})
            valid_struct = bool(fn.get("name")) and isinstance(fn.get("arguments"), str)
        ok = st == 200 and len(choices) >= 1 and valid_struct
        record("tool_calling", ok, {"status": st, "tool_calls_count": len(tool_calls), "finish_reason": choices[0].get("finish_reason") if choices else None})
    except Exception as e:
        record("tool_calling", False, {"error": str(e)})

    # Step 4: Vision 入力
    if skip_vision:
        record("vision_input", True, {"skipped": True})
    else:
        try:
            payload = {
                "model": model,
                "stream": False,
                "temperature": 0,
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Acknowledge the image in one short word."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                        ],
                    }
                ],
            }
            st, resp = _http_post_json(base + "/v1/chat/completions", payload, timeout)
            choices = resp.get("choices") or []
            msg = (choices[0].get("message") if choices else None) or {}
            txt = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
            ok = st == 200 and len(choices) >= 1 and len(txt.strip()) > 0
            record("vision_input", ok, {"status": st, "reply_len": len(txt.strip())})
        except Exception as e:
            record("vision_input", False, {"error": str(e)})

    # Step 5: 連続応答健全性（/metrics 再確認）
    try:
        st_m, m = _http_get_json(base + "/metrics", timeout)
        ok = st_m == 200 and m.get("engine_failure") is None
        record("post_metrics_health", ok, {"status": st_m, "engine_failure": m.get("engine_failure")})
    except Exception as e:
        record("post_metrics_health", False, {"error": str(e)})

    elapsed = round(time.time() - t_start, 3)
    all_ok = all(s["ok"] for s in steps)
    return {"ok": all_ok, "elapsed_s": elapsed, "url": base, "steps": steps}


def _run_self_test():
    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                data = {"loaded": True}
            elif self.path == "/metrics":
                data = {"engine": {"version": "mock"}, "totals": {"requests": 1}, "engine_failure": None}
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                c1 = json.dumps({"choices": [{"delta": {"content": "OK"}}]}).encode("utf-8")
                c2 = json.dumps({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 1}}).encode("utf-8")
                self.wfile.write(b"data: " + c1 + b"\n\n")
                self.wfile.write(b"data: " + c2 + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                return
            if body.get("tools"):
                resp = {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "call_1", "type": "function", "function": {"name": "add_numbers", "arguments": '{"a":2,"b":3}'}}
                                ],
                            },
                        }
                    ]
                }
            else:
                resp = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = run_smoke(f"http://127.0.0.1:{port}", timeout=5.0)
    finally:
        srv.shutdown()
        srv.server_close()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hermes API & Vision smoke check")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="default")
    ap.add_argument("--timeout", type=float, default=25.0)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    res = _run_self_test() if args.self_test else run_smoke(args.url, model=args.model, timeout=args.timeout, skip_vision=args.skip_vision)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    print(txt)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
