# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Phase XT-10B: Reproducible Japanese + Practical Hybrid STRP v1 Expert Profile Calibrator for ArcHitecture-X.

Generates `expert-profile-ja-v1.bin` ((40, 320) STRP v1) from 24 clean synthetic multi-domain prompts
(strictly disjoint in topic and wording from Slot 2 benchmark evaluation prompts: zero data leakage)
by tokenizing with DeepSeek-V4.1 official chat template and driving `architec-ds4.exe --train-profile`.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# 24 clean synthetic prompts across 5 domains (100% disjoint from Slot 2 JA4 / JA_LONG / CVEC_SPEED prompts)
CALIBRATION_PROMPTS: list[tuple[str, str]] = [
    # --- 1. Japanese Technical Explanations (6) ---
    (
        "ja_tech_01_raft",
        "分散合意アルゴリズムであるRaftにおけるリーダー選出、ログ複製、スプリットブレイン防止の仕組みを、"
        "任期番号（Term）と過半数クォーラムの役割に着目して日本語で分かりやすく解説してください。",
    ),
    (
        "ja_tech_02_tls13",
        "TLS 1.3のハンドシェイクがTLS 1.2と比べてなぜ1-RTTに短縮されたのか、鍵交換（ECDHE）、"
        "前方秘匿性（Forward Secrecy）、0-RTT再開時のリプレイ攻撃対策を含めて日本語で説明してください。",
    ),
    (
        "ja_tech_03_pg_mvcc",
        "PostgreSQLのMVCC（多版同時実行制御）とWAL（Write-Ahead Logging）がどのように連携して"
        "読み書きの並行性とクラッシュリカバリを両立しているか、VACUUMの必要性も含めて日本語で解説してください。",
    ),
    (
        "ja_tech_04_quic",
        "HTTP/3の基盤となるQUICプロトコルがTCPのHead-of-Lineブロッキングをどのように解消しているか、"
        "ストリーム多重化・接続マイグレーション・UDP上の再送制御の観点から日本語で述べてください。",
    ),
    (
        "ja_tech_05_ebpf",
        "LinuxカーネルにおけるeBPFプログラムの検証器（Verifier）による安全性保証と、XDPを用いた"
        "高速パケットフィルタリングおよびシステム観測（Observability）への応用を日本語で解説してください。",
    ),
    (
        "ja_tech_06_euv",
        "先端半導体製造におけるEUV（極端紫外線）リソグラフィの光源生成、多層膜反射ミラー光学系、"
        "レジスト化学増幅と歩留まり管理の難しさについて日本語で体系的に説明してください。",
    ),
    # --- 2. Japanese Summaries & Business Documents (6) ---
    (
        "ja_biz_01_grid",
        "太陽光や風力などの変動性再生可能エネルギーを電力系統へ大量導入する際、出力変動の吸収と慣性力の確保が"
        "重要課題となっている。近年は系統用大型蓄電池の併設、需要側リソースを束ねる仮想発電所（VPP）の運用、"
        "広域連系線の運用容量拡大が進められている。この文章を技術課題・解決策・期待効果の3点で日本語要約してください。",
    ),
    (
        "ja_biz_02_supply",
        "国際的な物流遅延や自然災害リスクの高まりを受け、製造業では単一拠点への集中調達を見直す動きが強まっている。"
        "代替サプライヤーの事前認定、重要部材の安全在庫水準の動的見直し、設計段階からの部品共通化を組み合わせることで、"
        "コスト増を抑えながら供給継続性を高める取り組みが成果を上げている。要点を箇条書きで日本語にまとめてください。",
    ),
    (
        "ja_biz_03_ehr",
        "医療機関間での電子カルテ情報共有を推進するには、データ形式の標準化（HL7 FHIR準拠）だけでなく、"
        "患者同意の厳格な管理、アクセス権限の細粒度制御、災害時でも参照可能な冗長基盤の整備が求められる。"
        "上記の内容について、導入推進会議向けの短い概要メモを日本語で作成してください。",
    ),
    (
        "ja_biz_04_agri",
        "施設園芸におけるスマート灌漑システムは、土壌水分・日射量・ハウス内飽差をセンサーで連続計測し、"
        "作物の生育段階に応じて養液供給量を自動制御する。熟練農家の経験則を数値モデル化することで、"
        "水資源と肥料の消費量を削減しつつ糖度や品質のばらつきを抑える効果が報告されている。日本語で簡潔に要約してください。",
    ),
    (
        "ja_biz_05_logistics",
        "都市部の商業施設向け配送では、複数事業者が個別にトラックを運行する非効率と荷待ち時間の増大が課題である。"
        "郊外の共同配送センターで荷物を集約し、時間帯指定の予約バースと積載率最適化を組み合わせる共同配送モデルは、"
        "CO2排出量と運転手不足の双方を緩和する有効な手段とされている。導入の利点と前提条件を日本語で整理してください。",
    ),
    (
        "ja_biz_06_postmortem",
        "本番APIゲートウェイで設定ファイルの反映ミスにより約12分間503エラーが急増した事案について、"
        "非難なきポストモーテム（Blameless Postmortem）報告書の標準構成と、再発防止策（カナリア配信・"
        "自動構文検証・即時ロールバック手順）の書き方を日本語でまとめてください。",
    ),
    # --- 3. Japanese Logic & Quantitative Reasoning (4) ---
    (
        "ja_logic_01_sched",
        "工場の加工ラインで製品X・Y・Zを1台ずつ順に処理します。各製品の加工時間はXが40分、Yが25分、Zが55分です。"
        "ただしZの加工開始前に10分の段取り替えが必要で、XはYより先に完了していなければなりません。"
        "総完了時刻と平均滞留時間を最小にする投入順序を日本語で段階的に導出してください。",
    ),
    (
        "ja_logic_02_bayes",
        "ある電子部品の不良率は全体で2%です。自動外観検査装置は不良品を95%の確率で「不良」と判定しますが、"
        "良品を4%の確率で誤って「不良」と判定します。検査装置が「不良」と判定した部品が本当に不良品である"
        "事後確率をベイズの定理を用いて日本語で計算手順つきで求めてください。",
    ),
    (
        "ja_logic_03_graph",
        "5つの倉庫S, A, B, C, Tがあり、有向辺の容量は S->A:12, S->B:8, A->B:4, A->C:7, B->C:6, B->T:5, C->T:11 です。"
        "SからTへの最大フロー量と最小カットを構成する辺の集合を、増加パスを追いながら日本語で説明してください。",
    ),
    (
        "ja_logic_04_crypto",
        "3人の担当者（佐藤・鈴木・高橋）がそれぞれ鍵管理・監査ログ・障害対応のうち1つを専任しています。"
        "「佐藤は監査ログではない」「鈴木が障害対応なら高橋は鍵管理」「高橋は監査ログではない」「鈴木は鍵管理ではない」"
        "という4条件がすべて成り立つ組み合わせをすべて列挙し、日本語で根拠を示してください。",
    ),
    # --- 4. Japanese Narrative Prose (4) ---
    (
        "ja_prose_01_clock",
        "梅雨明けの朝、古い港町の坂道にある小さな時計修理店を舞台に、店主が祖父の代から預かり続けている"
        "真鍮製の懐中時計を分解掃除しながら、街の移り変わりを静かに思い返す短編情景を日本語で書いてください。",
    ),
    (
        "ja_prose_02_obs",
        "深い雪に閉ざされた山間の小さな天文台で、冬の晴れた深夜に観測日誌をつけている若手研究員の視点から、"
        "ドームが開く音と澄んだ星空の描写を織り交ぜた落ち着いた日本語の散文を書いてください。",
    ),
    (
        "ja_prose_03_lantern",
        "夏祭りの前夜、川沿いの工房で竹ひごに和紙を張り終えた提灯職人が、最後の朱文字を筆で入れながら"
        "翌晩の灯りを想像する一場面を、五感の描写を豊かに使って日本語で表現してください。",
    ),
    (
        "ja_prose_04_train",
        "紅葉が始まった渓谷を走る単線の気動車に乗り、途中の無人駅で降りて古い木造待合室のベンチに腰掛けるまでの"
        "穏やかな旅の記録を、自然な日本語のエッセイ調で書いてください。",
    ),
    # --- 5. Practical Code & Structured Tool JSON (4) ---
    (
        "code_01_cpp_ring",
        "C++20で単一生産者・単一消費者（SPSC）向けのロックフリーリングバッファを実装する際の"
        "`std::atomic` のメモリオーダリング（acquire/release）とキャッシュライン偽共有（false sharing）対策を、"
        "簡潔なコード例と日本語コメント付きで示してください。",
    ),
    (
        "code_02_py_ratelimit",
        "Pythonの `asyncio` でトークンバケット方式の非同期レートリミッタクラスを実装してください。"
        "バースト許容量・毎秒補充率・タイムアウト待機をサポートし、エッジケースの解説を日本語で添えてください。",
    ),
    (
        "code_03_tool_json",
        "在庫管理APIの呼び出しパラメータとして、倉庫コード・SKU配列・最低在庫閾値・ソート順を含む"
        "厳密なJSONオブジェクトと対応するJSON Schema定義を作成し、各フィールドのバリデーション規約を日本語で説明してください。",
    ),
    (
        "code_04_sql_plan",
        "注文テーブル（orders）と明細テーブル（order_items）の結合クエリがフルスキャンで遅延している場面を想定し、"
        "複合インデックス設計、カバリングインデックスの活用、`EXPLAIN ANALYZE` の確認ポイントをSQL例と日本語で解説してください。",
    ),
]


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_tokenizer_and_codec(repo_root: Path):
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from own.serve import chat_codec, ds41_codec  # noqa: PLC0415

    return chat_codec, ds41_codec


def build_token_sequences(
    tokenizer_dir: Path,
    *,
    thinking: bool = False,
    limit: int | None = None,
) -> list[tuple[str, list[int]]]:
    chat_codec, ds41_codec = _load_tokenizer_and_codec(_resolve_repo_root())
    tok = chat_codec.load_tokenizer(str(tokenizer_dir))
    prompts = CALIBRATION_PROMPTS[:limit] if limit is not None else CALIBRATION_PROMPTS
    seqs: list[tuple[str, list[int]]] = []
    for pid, user_text in prompts:
        messages = [{"role": "user", "content": user_text}]
        prompt_s, sp_s, _, _ = ds41_codec.render_ds41_messages(
            messages,
            enable_thinking=thinking,
        )
        ids = ds41_codec.encode_ds41_prompt(tok, prompt_s, sp_s)
        seqs.append((pid, [int(x) for x in ids]))
    return seqs


def read_strp_v1(path: Path) -> tuple[int, int, int, list[tuple[int, int]]]:
    """Read STRP v1 binary profile -> (n_layers, n_expert, slots, ranked[(layer, expert)])."""
    data = path.read_bytes()
    if len(data) < 24 or data[:4] != b"STRP":
        raise ValueError(f"Not a valid STRP file: {path}")
    version, n_layers, n_expert, slots, n_ranked = struct.unpack_from("<5I", data, 4)
    if version != 1:
        raise ValueError(f"Unsupported STRP version {version}: {path}")
    ranked: list[tuple[int, int]] = []
    off = 24
    for _ in range(n_ranked):
        l, e = struct.unpack_from("<2H", data, off)
        ranked.append((int(l), int(e)))
        off += 4
    return int(n_layers), int(n_expert), int(slots), ranked


def write_strp_v1(path: Path, n_layers: int, n_expert: int, ranked: list[tuple[int, int]]) -> None:
    """Write byte-exact STRP v1 binary profile (compatible with own/runtime/expert_profile_io.hpp)."""
    total = n_layers * n_expert
    n_ranked = len(ranked)
    slots = max(total, n_ranked)
    rank_tbl = [-1] * total
    for r, (l, e) in enumerate(ranked):
        rank_tbl[l * n_expert + e] = r
    buf = bytearray()
    buf.extend(b"STRP")
    buf.extend(struct.pack("<5I", 1, n_layers, n_expert, slots, n_ranked))
    for l, e in ranked:
        buf.extend(struct.pack("<2H", l, e))
    buf.extend(struct.pack(f"<{total}i", *rank_tbl))
    path.write_bytes(bytes(buf))


def blend_strp_rrf(
    ja_ranked: list[tuple[int, int]],
    base_ranked: list[tuple[int, int]],
    n_layers: int,
    n_expert: int,
    *,
    w_ja: float = 0.65,
    k: float = 600.0,
) -> list[tuple[int, int]]:
    """Reciprocal Rank Fusion (RRF) blending JA+Practical calibration with base (EN/Code/JSON) prior.

    Keeps top JA experts in L1 while preventing cold-in-JA Code/JSON/EN experts from falling to L3 NVMe.
    """
    w_base = 1.0 - w_ja
    total = n_layers * n_expert
    r_ja = {pair: idx for idx, pair in enumerate(ja_ranked)}
    r_base = {pair: idx for idx, pair in enumerate(base_ranked)}
    scored: list[tuple[float, int, int]] = []
    for l in range(n_layers):
        for e in range(n_expert):
            pair = (l, e)
            ia = r_ja.get(pair, total)
            ib = r_base.get(pair, total)
            sc = (w_ja / (k + float(ia))) + (w_base / (k + float(ib)))
            scored.append((sc, l, e))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [(l, e) for _, l, e in scored]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Calibrate ArcHitecture-X Japanese + Practical Hybrid STRP v1 expert profile."
    )
    ap.add_argument("--ds4-exe", required=False, default="", help="Path to architec-ds4.exe")
    ap.add_argument("--pack-dir", required=False, default="", help="Path to DS4 pack directory")
    ap.add_argument("--tokenizer", required=False, default="", help="Tokenizer directory (default: <pack-dir>/tokenizer)")
    ap.add_argument("--out-profile", required=False, default="", help="Output STRP v1 .bin path (default: <pack-dir>/expert-profile-ja-v1.bin)")
    ap.add_argument("--base-profile", default="", help="Base STRP v1 prior to RRF-blend (default: <pack-dir>/expert-profile-init.bin if present)")
    ap.add_argument("--blend-ja-weight", type=float, default=0.65, help="RRF weight for JA+Practical calibration vs base prior (default: 0.65)")
    ap.add_argument("--blend-k", type=float, default=600.0, help="RRF smoothing constant K (default: 600.0)")
    ap.add_argument("--no-blend", action="store_true", help="Disable RRF blend with base profile")
    ap.add_argument("--blend-only", default="", help="Skip GPU calibration and RRF-blend an existing JA raw STRP v1 path with --base-profile -> --out-profile")
    ap.add_argument("--mirror-experts", default="", help="Optional mirror experts.bin path")
    ap.add_argument("--engram-gguf", default="", help="Optional Engram GGUF path")
    ap.add_argument("--l2-gb", type=float, default=16.0, help="L2 budget GiB for calibration run")
    ap.add_argument("--vram-reserve-gb", type=float, default=1.2, help="VRAM reserve GiB")
    ap.add_argument("--thinking", action="store_true", help="Render prompts with thinking=True (default: False)")
    ap.add_argument("--limit", type=int, default=None, help="Optional max number of prompts (default: all 24)")
    ap.add_argument("--dry-run", action="store_true", help="Validate prompt corpus & print summary JSON without invoking GPU")
    args = ap.parse_args(argv)

    if args.blend_only:
        ja_p = Path(args.blend_only)
        base_p = Path(args.base_profile)
        out_p = Path(args.out_profile)
        nl, ne, _, ja_r = read_strp_v1(ja_p)
        nl_b, ne_b, _, base_r = read_strp_v1(base_p)
        if (nl, ne) != (nl_b, ne_b):
            raise ValueError(f"Profile shape mismatch: ja={(nl, ne)} vs base={(nl_b, ne_b)}")
        blended = blend_strp_rrf(ja_r, base_r, nl, ne, w_ja=args.blend_ja_weight, k=args.blend_k)
        write_strp_v1(out_p, nl, ne, blended)
        print(
            f"[calibrate_ds4_ja_profile] OK (blend-only): w_ja={args.blend_ja_weight:.2f} K={args.blend_k:.0f} "
            f"-> {out_p} ({out_p.stat().st_size} bytes)",
            flush=True,
        )
        return 0

    if args.dry_run:
        summary = {
            "origin": "own (ArcHitecture)",
            "prompt_count": len(CALIBRATION_PROMPTS[: args.limit] if args.limit else CALIBRATION_PROMPTS),
            "prompt_ids": [pid for pid, _ in (CALIBRATION_PROMPTS[: args.limit] if args.limit else CALIBRATION_PROMPTS)],
            "thinking": bool(args.thinking),
        }
        if args.tokenizer and Path(args.tokenizer).exists():
            seqs = build_token_sequences(Path(args.tokenizer), thinking=args.thinking, limit=args.limit)
            summary["total_tokens"] = sum(len(ids) for _, ids in seqs)
            summary["per_prompt_tokens"] = {pid: len(ids) for pid, ids in seqs}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if not args.ds4_exe or not args.pack_dir:
        ap.error("--ds4-exe and --pack-dir are required unless --dry-run is set")

    pack_dir = Path(args.pack_dir)
    tok_dir = Path(args.tokenizer) if args.tokenizer else (pack_dir / "tokenizer")
    out_profile = Path(args.out_profile) if args.out_profile else (pack_dir / "expert-profile-ja-v1.bin")

    seqs = build_token_sequences(tok_dir, thinking=args.thinking, limit=args.limit)
    total_toks = sum(len(ids) for _, ids in seqs)
    print(
        f"[calibrate_ds4_ja_profile] prompts={len(seqs)} total_tokens={total_toks} out={out_profile}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="ds4_ja_calib_") as tmp:
        tmp_dir = Path(tmp)
        tok_files: list[str] = []
        for pid, ids in seqs:
            tf = tmp_dir / f"{pid}.txt"
            tf.write_text(" ".join(str(x) for x in ids) + "\n", encoding="utf-8")
            tok_files.append(str(tf))

        cmd = [
            str(Path(args.ds4_exe)),
            "--pack-dir",
            str(pack_dir),
            "--train-profile",
            ",".join(tok_files),
            "--expert-profile-save",
            str(out_profile),
            "--l2-gb",
            f"{args.l2_gb:.1f}",
            "--vram-reserve-gb",
            f"{args.vram_reserve_gb:.1f}",
            "--no-l1-dynamic-promote",
        ]
        if args.mirror_experts:
            cmd.extend(["--mirror-experts", str(args.mirror_experts)])
        if args.engram_gguf:
            cmd.extend(["--engram-gguf", str(args.engram_gguf)])

        print(f"[calibrate_ds4_ja_profile] exec: {' '.join(cmd[:8])} ...", flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            print(f"[calibrate_ds4_ja_profile] ERROR: architec-ds4 exited with rc={proc.returncode}", file=sys.stderr)
            return int(proc.returncode)

    if not out_profile.is_file() or out_profile.stat().st_size == 0:
        print(f"[calibrate_ds4_ja_profile] ERROR: output profile missing: {out_profile}", file=sys.stderr)
        return 2

    base_profile = Path(args.base_profile) if args.base_profile else (pack_dir / "expert-profile-init.bin")
    if not args.no_blend and base_profile.is_file() and base_profile.resolve() != out_profile.resolve():
        nl, ne, _, ja_r = read_strp_v1(out_profile)
        nl_b, ne_b, _, base_r = read_strp_v1(base_profile)
        if (nl, ne) == (nl_b, ne_b):
            blended = blend_strp_rrf(ja_r, base_r, nl, ne, w_ja=args.blend_ja_weight, k=args.blend_k)
            write_strp_v1(out_profile, nl, ne, blended)
            print(
                f"[calibrate_ds4_ja_profile] RRF blended with {base_profile.name} "
                f"(w_ja={args.blend_ja_weight:.2f}, K={args.blend_k:.0f})",
                flush=True,
            )

    print(
        f"[calibrate_ds4_ja_profile] OK: wrote {out_profile} ({out_profile.stat().st_size} bytes)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
