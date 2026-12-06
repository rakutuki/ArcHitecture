# Origin: own (ArcHitecture)
"""own/harness/test_launch_guard.py - launch_guard.py の単体テスト。"""
import http.server
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout

from own.harness import launch_guard as lg


class TestLaunchGuard(unittest.TestCase):
    def test_self_test_passes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = lg.main(["--self-test"])
        self.assertEqual(rc, 0)
        d = json.loads(buf.getvalue())
        self.assertTrue(d["ok"])

    def test_slow_lottery_log_returns_exit_2(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".log") as tf:
            tf.write(
                "QSA layers: q8 0.19 attention 1.00 | total 85.00 M ticks/window over 10 windows\n"
                "QSA layers: q8 0.19 attention 6.12 | total 80.50 M ticks/window over 50 windows\n"
            )
            path = tf.name
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lg.main(["--log", path, "--skip-probe", "--max-qsa-att", "5.5"])
            self.assertEqual(rc, 2)
            out = json.loads(buf.getvalue())
            self.assertFalse(out["ok"])
            self.assertTrue(out["recommend_restart"])
            self.assertTrue(any("qsa_attention_high" in r for r in out["reasons"]))
        finally:
            os.unlink(path)

    def test_fast_log_and_mock_http_returns_exit_0(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "loaded": True}).encode("utf-8")
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                body = json.dumps({
                    "choices": [{"message": {"content": "1 2 3"}}],
                    "usage": {"completion_tokens": 16},
                    "timings": {"predicted_per_second": 71.2},
                }).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".log") as tf:
            tf.write("QSA layers: q8 0.19 attention 4.29 | total 76.50 M ticks/window over 52 windows\n")
            path = tf.name
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lg.main(["--url", url, "--log", path, "--max-qsa-att", "5.5", "--min-decode-tps", "60.0"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertEqual(out["metrics"]["probe_tok_s"], 71.2)
            self.assertEqual(out["metrics"]["qsa_attention_ticks"], 4.29)
        finally:
            srv.shutdown()
            srv.server_close()
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
