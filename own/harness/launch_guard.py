# Origin: own (ArcHitecture)
"""own/harness/launch_guard.py - 起動くじ自己診断ガード（QSA Attention ticks / 初速チェック）。"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_MAX_QSA_ATT = 5.5
DEFAULT_MIN_DECODE_TPS = 58.0

_QSA_RE = re.compile(
    r"QSA layers:.*?attention\s+([0-9]+(?:\.[0-9]+)?).*?total\s+([0-9]+(?:\.[0-9]+)?)\s+M ticks/window over\s+(\d+)\s+windows"
)
_DEC_TIMING_RE = re.compile(
    r"decode timing:\s+(\d+)\s+windows,\s+avg T\s+[0-9.]+,\s+[0-9.]+\s+tokens/window,\s+([0-9]+(?:\.[0-9]+)?)\s+ms/window"
)
_GEN_TPS_RE = re.compile(r"generated in\s+\d+\s+ms\s+\(([0-9]+(?:\.[0-9]+)?)\s+tok/s\)")


def parse_engine_metrics(log_text: str, min_windows: int = 1) -> dict:
    """エンジンログテキストから最新の QSA Attention ticks・decode timing 等を抽出する。"""
    qsa_matches = []
    for m in _QSA_RE.finditer(log_text or ""):
        win = int(m.group(3))
        if win >= min_windows:
            qsa_matches.append((float(m.group(1)), float(m.group(2)), win))

    # 実デコード窓 (>= 10 windows) があればそちらを優先する
    long_qsa = [x for x in qsa_matches if x[2] >= 10]
    chosen_qsa = long_qsa[-1] if long_qsa else (qsa_matches[-1] if qsa_matches else None)

    dec_matches = []
    for m in _DEC_TIMING_RE.finditer(log_text or ""):
        dec_matches.append((int(m.group(1)), float(m.group(2))))

    tps_matches = [float(m.group(1)) for m in _GEN_TPS_RE.finditer(log_text or "")]

    return {
        "qsa_attention_ticks": chosen_qsa[0] if chosen_qsa else None,
        "total_ticks_m": chosen_qsa[1] if chosen_qsa else None,
        "qsa_windows": chosen_qsa[2] if chosen_qsa else None,
        "decode_ms_per_window": dec_matches[-1][1] if dec_matches else None,
        "last_gen_tok_s": tps_matches[-1] if tps_matches else None,
    }


def evaluate_launch(
    metrics: dict,
    max_qsa_att: float = DEFAULT_MAX_QSA_ATT,
    min_decode_tps: float = DEFAULT_MIN_DECODE_TPS,
) -> tuple[bool, list[str]]:
    """抽出メトリクス・プローブ結果を評価し (健全なら True, 異常理由リスト) を返す。"""
    reasons: list[str] = []
    if metrics.get("probe_ok") is False:
        reasons.append(f"probe_failed: {metrics.get('probe_error', 'unknown')}")

    att = metrics.get("qsa_attention_ticks")
    if att is not None and att > max_qsa_att:
        reasons.append(f"qsa_attention_high: {att:.3f} > {max_qsa_att:.3f}")

    tps = metrics.get("probe_tok_s")
    if tps is None:
        tps = metrics.get("last_gen_tok_s")
    if tps is not None and tps < min_decode_tps:
        reasons.append(f"decode_tps_low: {tps:.2f} < {min_decode_tps:.2f}")

    return len(reasons) == 0, reasons


def probe_http(base_url: str, max_tokens: int = 32, timeout_s: float = 20.0) -> dict:
    """起動中の :8080 へ /health 確認＋短尺チャットプローブを送信して初速を計測する。"""
    u = base_url.rstrip("/")
    res = {"probe_ok": False, "health_ok": False, "probe_tok_s": None, "probe_error": None}
    try:
        with urllib.request.urlopen(u + "/health", timeout=timeout_s) as r:
            h = json.loads(r.read().decode("utf-8", "replace"))
            if r.status != 200 or not h.get("loaded"):
                res["probe_error"] = f"health not ready: status={r.status}, loaded={h.get('loaded')}"
                return res
            res["health_ok"] = True
    except Exception as e:
        res["probe_error"] = f"health error: {e}"
        return res

    payload = {
        "model": "default",
        "stream": False,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": "1から20までの整数を空白区切りで順に出力してください。"}],
    }
    req = urllib.request.Request(
        u + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            body = json.loads(r.read().decode("utf-8", "replace"))
        dt = max(time.perf_counter() - t0, 1e-6)
        usage = body.get("usage") or {}
        comp_tok = usage.get("completion_tokens")
        timings = body.get("timings") or {}
        if isinstance(timings.get("predicted_per_second"), (int, float)):
            res["probe_tok_s"] = round(float(timings["predicted_per_second"]), 2)
        elif isinstance(comp_tok, (int, float)) and comp_tok > 0:
            res["probe_tok_s"] = round(float(comp_tok) / dt, 2)
        res["probe_ok"] = True
    except Exception as e:
        res["probe_error"] = f"chat error: {e}"
    return res


def run_self_test() -> int:
    """外部通信なしでパーサおよび判定ゲート境界の自己検証を実行する。"""
    fast_log = (
        "strata decode timing: 52 windows, avg T 3.44, 2.48 tokens/window, 33.40 ms/window = verify 28.0\n"
        "strata decode GPU stages (millions of device-clock ticks per window): GDN layers: q8 6.7 | "
        "QSA layers: q8 0.19 attention 4.28 gate 0.09 | total 76.55 M ticks/window over 52 windows\n"
        "strata serve: prompt 100 tokens = 0 reused + 100 read in 20 ms (5000.0 tok/s), 64 generated in 900 ms (71.1 tok/s)\n"
    )
    slow_log = (
        "strata decode GPU stages (millions of device-clock ticks per window): GDN layers: q8 6.8 | "
        "QSA layers: q8 0.19 attention 6.23 gate 0.09 | total 81.18 M ticks/window over 53 windows\n"
    )
    m_fast = parse_engine_metrics(fast_log)
    assert m_fast["qsa_attention_ticks"] == 4.28, m_fast
    assert m_fast["last_gen_tok_s"] == 71.1, m_fast
    ok_fast, r_fast = evaluate_launch({**m_fast, "probe_ok": True, "probe_tok_s": 70.0})
    assert ok_fast and r_fast == [], (ok_fast, r_fast)

    m_slow = parse_engine_metrics(slow_log)
    assert m_slow["qsa_attention_ticks"] == 6.23, m_slow
    ok_slow, r_slow = evaluate_launch({**m_slow, "probe_ok": True, "probe_tok_s": 69.0})
    assert not ok_slow and any("qsa_attention_high" in x for x in r_slow), (ok_slow, r_slow)

    ok_low_tps, r_tps = evaluate_launch({"probe_ok": True, "probe_tok_s": 50.0})
    assert not ok_low_tps and any("decode_tps_low" in x for x in r_tps), (ok_low_tps, r_tps)

    # Phase 30 Track B: the engine now logs "architec ..."; the old "strata ..." form must parse to the same values.
    new_log = fast_log.replace("strata ", "architec ")
    assert "strata" not in new_log, new_log
    m_new = parse_engine_metrics(new_log)
    assert m_new == m_fast, (m_new, m_fast)
    assert m_new["qsa_attention_ticks"] == 4.28 and m_new["last_gen_tok_s"] == 71.1, m_new
    m_new_slow = parse_engine_metrics(slow_log.replace("strata ", "architec "))
    assert m_new_slow == m_slow, (m_new_slow, m_slow)
    mixed = parse_engine_metrics(slow_log + new_log)   # a log that spans the rename
    assert mixed["last_gen_tok_s"] == 71.1, mixed

    print(json.dumps({"self_test": True, "ok": True, "fast_metrics": m_fast, "slow_reasons": r_slow}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ArcHitecture 起動くじ自己診断ガード")
    ap.add_argument("--url", default=DEFAULT_URL, help="検査対象エンドポイント URL")
    ap.add_argument("--log", default="", help="エンジンログファイルパス（任意）")
    ap.add_argument("--max-qsa-att", type=float, default=DEFAULT_MAX_QSA_ATT, help="QSA Attention ticks 上限（超で異常）")
    ap.add_argument("--min-decode-tps", type=float, default=DEFAULT_MIN_DECODE_TPS, help="最低許容 decode tok/s")
    ap.add_argument("--skip-probe", action="store_true", help="HTTP プローブをスキップしログのみ判定")
    ap.add_argument("--probe-tokens", type=int, default=32, help="プローブ時の max_tokens")
    ap.add_argument("--self-test", action="store_true", help="自己検証のみ実行")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    metrics: dict = {}
    if not args.skip_probe:
        metrics.update(probe_http(args.url, max_tokens=args.probe_tokens))
    if args.log:
        with open(args.log, encoding="utf-8", errors="replace") as f:
            metrics.update(parse_engine_metrics(f.read()))

    ok, reasons = evaluate_launch(metrics, max_qsa_att=args.max_qsa_att, min_decode_tps=args.min_decode_tps)
    out = {
        "ok": ok,
        "recommend_restart": not ok,
        "reasons": reasons,
        "thresholds": {"max_qsa_att": args.max_qsa_att, "min_decode_tps": args.min_decode_tps},
        "metrics": metrics,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
