# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Phase XT-11B: Zero-External-ML-Dependency DSpark Output-Stage Markov Bigram & Confidence Head
Japanese Self-Distillation Calibrator for ArcHitecture-X (748B 100% lossless).

Workflow:
  1. Collect teacher traces from 40 synthetic Japanese + practical code/JSON prompts
     (100% disjoint from JA4, JA 30Q, eval_cpp, eval_json, eval_ja_en evaluation benchmarks)
     by driving `architec-ds4.exe --serve --dump-dspark-calib <trace.bin>` with `BENCH_RUN`.
  2. Fit L2-anchored updates for:
       - `conf_proj.weight` [5376] (logistic regression anchored to base weights)
       - `markov_w1.weight` / `markov_w2.weight` [vocab, 256] (sparse Rank-256 margin/CE update
         with strong ASCII/code L2 protection and untouched unobserved rows)
     using the zero-dependency C++20 multi-threaded solver `architec-ds4-quant --calib-dspark-head`
     (with a pure-Python fallback for tiny synthetic unit tests).
  3. Write a brand-new calibrated DSpark GGUF (leaving the source GGUF 100% read-only and intact).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

GGUF_MAGIC = 0x46554747
DS4C_MAGIC = b"DS4C"
_COPY_CHUNK = 16 * 1024 * 1024

_TYPE_GEOM: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
}

# 40 clean synthetic prompts across 5 domains.
# Strictly disjoint in topic, wording, and structure from JA4 (CAP theorem, semiconductor summary,
# thread-safe LRU C++ review, 4-person language assignment puzzle), JA 30Q, eval_cpp (Dijkstra),
# eval_json, and eval_ja_en.
DSPARK_CALIB_PROMPTS: list[tuple[str, str]] = [
    # --- 1. Japanese Technical Explanations (10) ---
    (
        "xt11_tech_01_bplus",
        "リレーショナルデータベースのB+木インデックスが範囲検索とディスクI/O削減に適している理由を、"
        "内部ノードとリーフノードの連結構造およびページ分割の仕組みを含めて日本語で丁寧に解説してください。",
    ),
    (
        "xt11_tech_02_dnssec",
        "DNSSECがキャッシュポイズニング攻撃をどのように防ぐのか、RRSIG・DNSKEY・DSレコードによる"
        "信頼の連鎖（Chain of Trust）の検証手順を日本語で分かりやすく説明してください。",
    ),
    (
        "xt11_tech_03_gc_tri",
        "現代のプログラミング言語ランタイムで採用される三色マーキング（Tri-color Marking）と"
        "ライトバリア（Write Barrier）が、並行ガベージコレクションの停止時間短縮にどう寄与するか日本語で解説してください。",
    ),
    (
        "xt11_tech_04_nvme_ns",
        "NVMe SSDのマルチキュー設計（Submission Queue / Completion Queue）とDMA転送が、"
        "従来のAHCI/SATAと比べて高IOPSと低レイテンシを実現する仕組みを日本語で説明してください。",
    ),
    (
        "xt11_tech_05_h265",
        "動画圧縮規格HEVC（H.265）におけるイントラ予測・インター予測・動き補償・量子化・CABACエントロピー符号化の"
        "役割分担を、画質とビットレートのトレードオフに着目して日本語で述べてください。",
    ),
    (
        "xt11_tech_06_bgp",
        "インターネットのAS間経路制御を担うBGPにおいて、ASパス属性・ローカルプリファレンス・MEDが"
        "経路選択に与える影響と、RPKIによる経路ハイジャック対策を日本語で解説してください。",
    ),
    (
        "xt11_tech_07_lsm",
        "RocksDBなどのストレージエンジンで用いられるLSM-Tree（Log-Structured Merge-Tree）の"
        "MemTable・SSTable・コンパクション・ブルームフィルタの働きを日本語で体系的に説明してください。",
    ),
    (
        "xt11_tech_08_ecc_ram",
        "サーバー向けメモリで用いられるECC（誤り訂正符号）のハミング符号およびChipkill技術の仕組みと、"
        "ソフトエラー（宇宙線によるビット反転）対策としての重要性を日本語で解説してください。",
    ),
    (
        "xt11_tech_09_simd_vec",
        "CPUのSIMD命令を用いた自動ベクトル化が失敗しやすい典型パターン（ポインタエイリアシング、ループ依存、"
        "不規則メモリアクセス）と、データ指向設計（SoA化）による改善手法を日本語で説明してください。",
    ),
    (
        "xt11_tech_10_oauth_pkce",
        "OAuth 2.0の認可コードフローにおけるPKCE（Proof Key for Code Exchange）の役割を、"
        "code_verifierとcode_challengeの生成・検証手順と認可コード横取り防止の観点から日本語で解説してください。",
    ),
    # --- 2. Japanese Policy / Economy / Business Summaries (8) ---
    (
        "xt11_biz_01_water",
        "日本の多くの自治体では高度経済成長期に敷設された水道管の老朽化が進行しており、漏水率の上昇と"
        "更新費用の確保が深刻な課題となっている。衛星画像解析による漏水箇所の早期推定や、広域連携による"
        "維持管理の共同化が解決の鍵として注目されている。背景・技術・制度面の3点で日本語要約してください。",
    ),
    (
        "xt11_biz_02_port",
        "国際コンテナ港湾では大型船の寄港集中に伴うゲート前渋滞と荷役待機時間の増加が物流コストを押し上げている。"
        "AIを用いたコンテナ配置最適化、搬出入予約システムの義務化、遠隔操作ガントリークレーンの導入により、"
        "ターミナル処理能力と労働安全性を同時に引き上げる動きが広がっている。要点を日本語で整理してください。",
    ),
    (
        "xt11_biz_03_med_ai",
        "放射線画像診断の現場では検査件数の増加に対し専門医の偏在が課題となっている。読影支援ソフトウェアは"
        "見落としリスクの高い微細病変を強調表示することで医師の負担を軽減するが、最終診断責任の明確化と"
        "施設間データ分布差への継続的な精度監視が不可欠である。導入検討会向けの短いメモを日本語で作成してください。",
    ),
    (
        "xt11_biz_04_forest",
        "国内の人工林資源は伐採適齢期を迎えているものの、林道網の未整備や担い手不足により搬出コストが高く、"
        "国産材の安定供給が伸び悩んでいる。航空レーザ測量による森林資源量の高精度把握と、CLTなどの"
        "中高層木造建築向け高付加価値製品の開発が林業再生の柱とされている。日本語で簡潔にまとめてください。",
    ),
    (
        "xt11_biz_05_tourism",
        "人気観光地におけるオーバーツーリズム対策として、時間帯別のダイナミックプライシング、事前予約制の"
        "周遊パス導入、周辺地域への分散誘導アプリを組み合わせる自治体が増えている。住民の生活環境を守りながら"
        "地域消費額を高める持続可能な観光運営の論点を日本語で箇条書きにしてください。",
    ),
    (
        "xt11_biz_06_dr_plan",
        "基幹決済システムの広域災害対策（DR）計画を策定するにあたり、RPO（目標復旧時点）とRTO（目標復旧時間）の"
        "設定基準、アクティブ・スタンバイ構成とマルチリージョン構成のコスト比較、定期的なフェイルオーバー訓練の"
        "チェック項目を日本語で整理してください。",
    ),
    (
        "xt11_biz_07_recycle",
        "電気自動車の普及に伴い、使用済み車載リチウムイオン電池のリユースとレアメタル回収体制の構築が急務である。"
        "電池の劣化状態を統一基準で診断するバッテリーパスポートの整備と、湿式精錬によるコバルト・ニッケル"
        "高純度回収技術の商業化が循環型サプライチェーンの前提となる。日本語で要約してください。",
    ),
    (
        "xt11_biz_08_sla",
        "B2BクラウドサービスのSLA（サービス品質保証）を改定する際の社内レビュー文書として、稼働率99.9%と"
        "99.95%の許容ダウンタイム差、計画メンテナンスの除外規定、サービスクレジット返金条件の明記方法を"
        "分かりやすい日本語でまとめてください。",
    ),
    # --- 3. Japanese Logic, Math & Procedural Reasoning (6) ---
    (
        "xt11_logic_01_pipe",
        "空の水槽に給水管Aだけを使うと12分、給水管Bだけを使うと18分で満水になります。また排水管Cを"
        "開くと満水の状態から36分で空になります。最初にAとBを同時に4分間開いたあと、Cも同時に開いた場合、"
        "水槽が満水になるまで合計何分かかるか日本語で順を追って計算してください。",
    ),
    (
        "xt11_logic_02_prob",
        "袋の中に赤い玉が5個、白い玉が3個、青い玉が2個入っています。この袋から玉を戻さずに続けて3個取り出すとき、"
        "3個すべてが異なる色になる確率と、少なくとも1個が赤い玉である確率を日本語で途中式つきで求めてください。",
    ),
    (
        "xt11_logic_03_knapsack",
        "容量10 kgのリュックに4種類の機材（重量と価値は、P: 3kg/40点、Q: 4kg/55点、R: 5kg/65点、S: 6kg/85点）から"
        "重複なしで選んで詰めます。価値の合計が最大になる組み合わせと、動的計画法による表の埋め方を"
        "日本語で分かりやすく説明してください。",
    ),
    (
        "xt11_logic_04_meeting",
        "会議室1・2・3で午前9時から12時まで1時間枠の打ち合わせを割り当てます。企画部は9時不可、営業部は"
        "開発部より前の時間帯、開発部は会議室2を希望、法務部は11時枠固定という条件の下で、競合のない"
        "時間割案を2パターン日本語で提示し検算してください。",
    ),
    (
        "xt11_logic_05_compound",
        "元本100万円を年利4%（年1回複利）で運用する場合と、年利3.9%（半年複利）で運用する場合について、"
        "5年後の元利合計を概算比較し、複利頻度の違いが利回りに与える影響を日本語で説明してください。",
    ),
    (
        "xt11_logic_06_checklist",
        "小規模チームが本番データベースのメジャーバージョンアップ（例: PostgreSQL 15から17）を無停止または"
        "最小停止時間で実施するための事前検証・ロジカルレプリケーション切替・切り戻し判断基準を、"
        "時系列の実行手順として日本語で記述してください。",
    ),
    # --- 4. Japanese Narrative Prose & Essays (8) ---
    (
        "xt11_prose_01_bookshop",
        "秋の雨の日、大学の裏通りに佇む古書店の奥で、店主が水濡れした戦前の植物図鑑のページを和紙で丁寧に"
        "補修しながら、古い蔵書印の持ち主に思いを馳せる静かな情景を日本語の散文で書いてください。",
    ),
    (
        "xt11_prose_02_lighthouse",
        "冬の日本海に突き出た岬の灯台で、かつての灯台守の記録ノートが展示されている資料館を訪れた旅人が、"
        "潮風の音と回転レンズの光の軌跡を眺める一場面を落ち着いた日本語のエッセイ調で描いてください。",
    ),
    (
        "xt11_prose_03_pottery",
        "夜明け前の登り窯の前で、三日間の焼成を終えた陶芸家が薪の灰が冷めるのを待ちながら、炎の当たり具合で"
        "生まれる自然釉の景色を静かに想像する場面を、五感の描写を交えて日本語で書いてください。",
    ),
    (
        "xt11_prose_04_market",
        "初夏の朝六時、漁港の競り場から少し離れた商店街の魚屋が、氷を敷き詰めた木箱に旬のアジやイカを並べ、"
        "常連客と言葉を交わしながら開店準備を整える活気ある朝の風景を日本語で表現してください。",
    ),
    (
        "xt11_prose_05_tea",
        "新茶の季節、山あいの茶畑を見下ろす小さな製茶工場で、蒸し上がった茶葉の甘い香りが漂う中、"
        "揉捻機の音に耳を澄ませる職人の一日を穏やかな日本語の文章で綴ってください。",
    ),
    (
        "xt11_prose_06_ferry",
        "瀬戸内海の島々を結ぶ小さな連絡船の甲板に立ち、夕暮れの凪いだ海面に映る島の灯りと船尾の白波を"
        "眺めながら故郷へ帰る乗客の心境を、余韻のある日本語で書いてください。",
    ),
    (
        "xt11_prose_07_violin",
        "古い木造校舎の音楽室で、卒業を控えた弦楽部の部員が放課後の西日の中で松脂を弓に塗り、"
        "最後の定期演奏会に向けて静かに音合わせを始める情景を日本語で描写してください。",
    ),
    (
        "xt11_prose_08_garden",
        "雪解けの水が小川を満たす早春、植物園の温室と屋外の梅林を行き来しながら、芽吹き始めた枝先と"
        "土の匂いから季節の移ろいを感じ取る散歩記を自然な日本語で書いてください。",
    ),
    # --- 5. Japanese-Commented Code & Structured JSON (8) ---
    (
        "xt11_code_01_py_retry",
        "Pythonで指数バックオフとフルジッター（Full Jitter）を備えた同期・非同期両対応のリトライデコレータを"
        "標準ライブラリのみで実装し、べき等性に関する注意点を日本語で解説してください。",
    ),
    (
        "xt11_code_02_cpp_arena",
        "C++20で固定長バッファからアラインメント付きメモリを高速に切り出すモノトニック・アリーナアロケータを"
        "実装し、断片化回避と寿命管理の設計ポイントを日本語コメント付きで示してください。",
    ),
    (
        "xt11_code_03_py_csv_stream",
        "数GB規模のCSVログファイルをメモリ効率よくストリーミング集計し、時間帯別のエラー件数と"
        "上位5件のエラーコードを出力するPythonスクリプトと、I/O高速化の工夫を日本語で説明してください。",
    ),
    (
        "xt11_code_04_cpp_bitset",
        "C++20で動的ビットセットに対するpopcountと次のセットビット検索（find_next）を`std::countr_zero`で"
        "高速実装するクラスを書き、エッジケースの検証方法を日本語で解説してください。",
    ),
    (
        "xt11_code_05_json_deploy",
        "マイクロサービスのカナリアデプロイ設定を表す厳密なJSONオブジェクト（サービス名、トラフィック比率段階、"
        "自動ロールバック指標、通知先チャンネルを含む）とJSON Schemaを作成し、運用上の勘所を日本語で説明してください。",
    ),
    (
        "xt11_code_06_json_sensor",
        "工場IoTゲートウェイから送信する設備テレメトリのバッチJSONフォーマット（タイムスタンプ、機器ID、"
        "温度・振動・電流値の配列、異常フラグ）を設計し、欠損値処理とスキーマ互換性維持の方針を日本語で述べてください。",
    ),
    (
        "xt11_code_07_sql_window",
        "PostgreSQLのウィンドウ関数（`SUM() OVER`, `ROW_NUMBER()`, `LAG()`）を用いて、会員ごとの月次累計購入額と"
        "前月比増減率を1回のクエリで算出するSQL例と、実行計画上の注意点を日本語で解説してください。",
    ),
    (
        "xt11_code_08_rust_state",
        "Rustの型状態パターン（Typestate Pattern）を使って、未接続・接続済・認証済の通信クライアント状態遷移を"
        "コンパイル時に強制する簡潔なコード例と、実行時チェック削減の利点を日本語で説明してください。",
    ),
]


def align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


def tensor_nbytes(ggml_type: int, dims: list[int]) -> int:
    if not dims:
        return 0
    if ggml_type not in _TYPE_GEOM:
        raise ValueError(f"Unsupported GGML type {ggml_type}")
    be, bb = _TYPE_GEOM[ggml_type]
    if dims[0] % be != 0:
        raise ValueError(f"dims[0]={dims[0]} not divisible by {be} for type {ggml_type}")
    rows = 1
    for d in dims[1:]:
        rows *= d
    return rows * (dims[0] // be) * bb


def _read_exact(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise IOError(f"Unexpected EOF (wanted {n}, got {len(b)})")
    return b


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    return _read_exact(f, n).decode("utf-8")


def _skip_gguf_val(f, vtype: int) -> int | None:
    sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt_int = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 7: "<B", 10: "<Q", 11: "<q"}
    if vtype in fmt_int:
        return int(struct.unpack(fmt_int[vtype], _read_exact(f, sz_map[vtype]))[0])
    if vtype in sz_map:
        f.seek(sz_map[vtype], os.SEEK_CUR)
        return None
    if vtype == 8:
        _read_gguf_str(f)
        return None
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if et in (8, 9):
            for _ in range(cnt):
                _skip_gguf_val(f, et)
        else:
            if et not in sz_map:
                raise ValueError(f"Unknown GGUF array elem type {et}")
            f.seek(cnt * sz_map[et], os.SEEK_CUR)
        return None
    raise ValueError(f"Unknown GGUF KV type {vtype}")


def parse_gguf_raw(path: Path) -> dict:
    with path.open("rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<IIQQ", _read_exact(f, 24))
        if magic != GGUF_MAGIC or ver not in (2, 3):
            raise ValueError(f"Invalid GGUF header in {path}: magic=0x{magic:08x} ver={ver}")
        alignment = 32
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            ival = _skip_gguf_val(f, vtype)
            if key == "general.alignment" and ival and ival > 0:
                alignment = int(ival)
        tensors: list[dict] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            nd = struct.unpack("<I", _read_exact(f, 4))[0]
            dims = list(struct.unpack(f"<{nd}Q", _read_exact(f, 8 * nd)))
            tid, rel_off = struct.unpack("<IQ", _read_exact(f, 12))
            nb = tensor_nbytes(tid, dims)
            tensors.append({"name": name, "dims": dims, "type": tid, "offset": rel_off, "nbytes": nb})
        header_end = f.tell()
        data_start = align_up(header_end, alignment)
        for t in tensors:
            t["abs_off"] = data_start + t["offset"]
    return {
        "version": ver,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": alignment,
        "data_start": data_start,
        "tensors": tensors,
    }


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_token_sequences(
    tokenizer_dir: Path,
    *,
    thinking: bool = False,
    limit: int | None = None,
) -> list[tuple[str, list[int]]]:
    repo_root = _resolve_repo_root()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from own.serve import chat_codec, ds41_codec  # noqa: PLC0415

    tok = chat_codec.load_tokenizer(str(tokenizer_dir))
    prompts = DSPARK_CALIB_PROMPTS[:limit] if limit is not None else DSPARK_CALIB_PROMPTS
    seqs: list[tuple[str, list[int]]] = []
    for pid, user_text in prompts:
        messages = [{"role": "user", "content": user_text}]
        prompt_s, sp_s, _, _ = ds41_codec.render_ds41_messages(messages, enable_thinking=thinking)
        ids = ds41_codec.encode_ds41_prompt(tok, prompt_s, sp_s)
        seqs.append((pid, [int(x) for x in ids]))
    return seqs


def build_ascii_token_mask(tokenizer_dir: Path | None, vocab_size: int) -> bytes:
    """Return a byte array of length `vocab_size`: 1 = pure ASCII/code token (strong L2 anchor),
    0 = non-ASCII / Japanese / multibyte token (adaptive calibration)."""
    mask = bytearray(vocab_size)
    if tokenizer_dir is None or not tokenizer_dir.exists():
        return bytes(mask)
    tok_json = tokenizer_dir / "tokenizer.json"
    if not tok_json.is_file():
        return bytes(mask)
    try:
        obj = json.loads(tok_json.read_text(encoding="utf-8", errors="replace"))
        vocab = obj.get("model", {}).get("vocab", {})
        if isinstance(vocab, dict):
            for piece, tid in vocab.items():
                if not isinstance(tid, int) or not (0 <= tid < vocab_size):
                    continue
                # Byte-level BPE pieces use U+0120 (Ġ) / U+010A (Ċ) for ASCII spaces/newlines.
                s = piece.replace("\u0120", " ").replace("\u010a", "\n")
                if s and all(ord(ch) < 128 for ch in s):
                    mask[tid] = 1
    except Exception:
        pass
    return bytes(mask)


def read_trace_header(trace_path: Path) -> dict:
    with trace_path.open("rb") as f:
        hdr = _read_exact(f, 16)
    magic = hdr[:4]
    if magic != DS4C_MAGIC:
        raise ValueError(f"Invalid DS4C trace magic in {trace_path}: {magic!r}")
    ver, d_model, topk = struct.unpack("<3I", hdr[4:16])
    rec_bytes = 20 + d_model * 2 + topk * 8
    file_sz = trace_path.stat().st_size
    n_records = (file_sz - 16) // rec_bytes
    return {
        "version": ver,
        "d_model": d_model,
        "topk": topk,
        "rec_bytes": rec_bytes,
        "n_records": n_records,
        "file_bytes": file_sz,
    }


def _bf16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u & 0xFFFF) << 16))[0]


def _f32_to_bf16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def fit_dspark_head_pure_python(
    trace_path: Path,
    src_gguf: Path,
    meta: dict,
    *,
    mode: str = "both",
    ascii_mask: bytes | None = None,
    lambda_conf: float = 1.0,
    lambda_markov_ja: float = 0.5,
    lambda_markov_ascii: float = 4.0,
    epochs_markov: int = 12,
    epochs_conf: int = 40,
    lr_markov: float = 0.05,
    lr_conf: float = 0.05,
) -> tuple[dict[str, bytes], dict]:
    """Pure-Python zero-dependency fallback solver (ideal for synthetic unit tests & small traces)."""
    th = read_trace_header(trace_path)
    D = th["d_model"]
    K = th["topk"]
    N = th["n_records"]
    if N == 0:
        raise RuntimeError(f"Empty DS4C trace file: {trace_path}")

    tmap = {t["name"]: t for t in meta["tensors"]}
    t_conf = tmap["conf_proj.weight"]
    t_w1 = tmap["markov_w1.weight"]
    t_w2 = tmap["markov_w2.weight"]
    R = int(t_w1["dims"][0])
    V = int(t_w1["dims"][1])
    if len(ascii_mask or b"") != V:
        ascii_mask = bytes(V)

    with src_gguf.open("rb") as gf:
        gf.seek(t_conf["abs_off"])
        conf_w0 = list(struct.unpack(f"<{D + R}f", _read_exact(gf, (D + R) * 4)))
        gf.seek(t_w1["abs_off"])
        w1_raw = bytearray(_read_exact(gf, t_w1["nbytes"]))
        gf.seek(t_w2["abs_off"])
        w2_raw = bytearray(_read_exact(gf, t_w2["nbytes"]))

    records: list[tuple[int, int, int, int, list[float], list[int], list[float]]] = []
    obs_prev: set[int] = set()
    obs_cand: set[int] = set()
    with trace_path.open("rb") as tf:
        tf.seek(16)
        for _ in range(N):
            meta_b = _read_exact(tf, 20)
            prev_t, draft_t, teach_t, acc, _slot, _fl, _oc = struct.unpack("<iiiBBHf", meta_b)
            cb = struct.unpack(f"<{D}H", _read_exact(tf, D * 2))
            cf = [_bf16_to_f32(x) for x in cb]
            ids = list(struct.unpack(f"<{K}i", _read_exact(tf, K * 4)))
            lgs = list(struct.unpack(f"<{K}f", _read_exact(tf, K * 4)))
            records.append((prev_t, draft_t, teach_t, acc, cf, ids, lgs))
            if 0 <= prev_t < V:
                obs_prev.add(prev_t)
            for vid in ids:
                if 0 <= vid < V:
                    obs_cand.add(vid)

    def read_bf16_row(buf: bytearray, row: int) -> list[float]:
        off = row * R * 2
        return [_bf16_to_f32(u) for u in struct.unpack_from(f"<{R}H", buf, off)]

    def write_bf16_row(buf: bytearray, row: int, vals: list[float]) -> None:
        off = row * R * 2
        struct.pack_into(f"<{R}H", buf, off, *(_f32_to_bf16(v) for v in vals))

    w1_0 = {p: read_bf16_row(w1_raw, p) for p in obs_prev}
    w2_0 = {v: read_bf16_row(w2_raw, v) for v in obs_cand}
    w1_cur = {p: list(vec) for p, vec in w1_0.items()}
    w2_cur = {v: list(vec) for v, vec in w2_0.items()}

    n_train = max(1, int(N * 0.85))
    train_recs = records[:n_train]
    val_recs = records[n_train:] if n_train < N else records

    def eval_markov(recs):
        hits = 0
        for prev_t, _dt, teach_t, _acc, _cf, ids, lgs in recs:
            u = w1_cur[prev_t]
            best_id = ids[0]
            best_s = -1e38
            for vid, bl in zip(ids, lgs):
                wv = w2_cur[vid]
                s = bl + sum(a * b for a, b in zip(u, wv))
                if s > best_s:
                    best_s = s
                    best_id = vid
            if best_id == teach_t:
                hits += 1
        return hits / max(1, len(recs))

    train_top1_before = eval_markov(train_recs)
    val_top1_before = eval_markov(val_recs)
    if mode in ("both", "markov_only"):
        best_val = val_top1_before
        best_w1 = {p: list(v) for p, v in w1_cur.items()}
        best_w2 = {v: list(vec) for v, vec in w2_cur.items()}
        for ep in range(epochs_markov):
            g1 = {p: [0.0] * R for p in obs_prev}
            g2 = {v: [0.0] * R for v in obs_cand}
            inv_n = 1.0 / max(1, len(train_recs))
            for prev_t, _dt, teach_t, _acc, _cf, ids, lgs in train_recs:
                u = w1_cur[prev_t]
                scores = [bl + sum(a * b for a, b in zip(u, w2_cur[vid])) for vid, bl in zip(ids, lgs)]
                m_s = max(scores)
                exps = [math.exp(max(-60.0, s - m_s)) for s in scores]
                z = sum(exps) + 1e-12
                g1p = g1[prev_t]
                for idx_c, vid in enumerate(ids):
                    diff = (exps[idx_c] / z - (1.0 if vid == teach_t else 0.0)) * inv_n
                    wv = w2_cur[vid]
                    g2v = g2[vid]
                    for r in range(R):
                        g1p[r] += diff * wv[r]
                        g2v[r] += diff * u[r]
            step = lr_markov * (0.95 ** ep)
            for p, vec in w1_cur.items():
                lam = lambda_markov_ascii if ascii_mask[p] else lambda_markov_ja
                v0 = w1_0[p]
                gp = g1[p]
                for r in range(R):
                    vec[r] -= step * (gp[r] + lam * (vec[r] - v0[r]))
            for v, vec in w2_cur.items():
                lam = lambda_markov_ascii if ascii_mask[v] else lambda_markov_ja
                v0 = w2_0[v]
                gv = g2[v]
                for r in range(R):
                    vec[r] -= step * (gv[r] + lam * (vec[r] - v0[r]))
            va = eval_markov(val_recs)
            if va >= best_val:
                best_val = va
                best_w1 = {p: list(vec) for p, vec in w1_cur.items()}
                best_w2 = {v: list(vec) for v, vec in w2_cur.items()}
        w1_cur, w2_cur = best_w1, best_w2
        for p, vec in w1_cur.items():
            write_bf16_row(w1_raw, p, vec)
        for v, vec in w2_cur.items():
            write_bf16_row(w2_raw, v, vec)

    train_top1_after = eval_markov(train_recs)
    val_top1_after = eval_markov(val_recs)

    # Step B-1: Fit conf_proj.weight [D + R] against updated draft predictions
    conf_samples: list[tuple[list[float], float]] = []
    for prev_t, _dt, teach_t, _acc, cf, ids, lgs in records:
        u = w1_cur[prev_t]
        best_id = ids[0]
        best_s = -1e38
        for vid, bl in zip(ids, lgs):
            s = bl + sum(a * b for a, b in zip(u, w2_cur[vid]))
            if s > best_s:
                best_s = s
                best_id = vid
        y = 1.0 if best_id == teach_t else 0.0
        conf_samples.append((cf + u, y))

    tr_c = conf_samples[:n_train]
    va_c = conf_samples[n_train:] if n_train < N else conf_samples

    def eval_bce(w, samps):
        tot = 0.0
        for z, y in samps:
            lg = max(-30.0, min(30.0, sum(a * b for a, b in zip(w, z))))
            p = 1.0 / (1.0 + math.exp(-lg))
            tot += -(y * math.log(max(1e-7, p)) + (1.0 - y) * math.log(max(1e-7, 1.0 - p)))
        return tot / max(1, len(samps))

    conf_w = list(conf_w0)
    val_bce_before = eval_bce(conf_w, va_c)
    best_bce = val_bce_before
    best_cw = list(conf_w)
    inv_nc = 1.0 / max(1, len(tr_c))
    for ep in range(epochs_conf):
        grad = [lambda_conf * (conf_w[j] - conf_w0[j]) for j in range(D + R)]
        for z, y in tr_c:
            lg = max(-30.0, min(30.0, sum(a * b for a, b in zip(conf_w, z))))
            diff = (1.0 / (1.0 + math.exp(-lg)) - y) * inv_nc
            for j in range(D + R):
                grad[j] += diff * z[j]
        step = lr_conf * (0.97 ** ep)
        for j in range(D + R):
            conf_w[j] -= step * grad[j]
        vb = eval_bce(conf_w, va_c)
        if vb <= best_bce:
            best_bce = vb
            best_cw = list(conf_w)

    patches: dict[str, bytes] = {}
    if mode != "markov_only":
        patches["conf_proj.weight"] = struct.pack(f"<{D + R}f", *best_cw)
    if mode in ("both", "markov_only"):
        patches["markov_w1.weight"] = bytes(w1_raw)
        patches["markov_w2.weight"] = bytes(w2_raw)
    metrics = {
        "solver": "pure_python",
        "mode": mode,
        "n_records": N,
        "train_top1_before": round(train_top1_before, 6),
        "train_top1_after": round(train_top1_after, 6),
        "val_top1_before": round(val_top1_before, 6),
        "val_top1_after": round(val_top1_after, 6),
        "val_conf_bce_before": round(val_bce_before, 6),
        "val_conf_bce_after": round(val_bce_before if mode == "markov_only" else best_bce, 6),
        "updated_w1_rows": len(obs_prev) if mode in ("both", "markov_only") else 0,
        "updated_w2_rows": len(obs_cand) if mode in ("both", "markov_only") else 0,
    }
    return patches, metrics


def write_patched_gguf(src_gguf: Path, dst_gguf: Path, meta: dict, patches: dict[str, bytes]) -> dict:
    """Copy `src_gguf` byte-for-byte to `dst_gguf`, replacing ONLY the tensor data bytes in `patches`.
    Enforces non-destructive rule: `src_gguf` and `dst_gguf` must be distinct paths."""
    if src_gguf.resolve() == dst_gguf.resolve():
        raise ValueError("dst_gguf must differ from src_gguf (source GGUF is strictly read-only)")
    tmap = {t["name"]: t for t in meta["tensors"]}
    for name, payload in patches.items():
        if name not in tmap:
            raise KeyError(f"Patch tensor {name!r} not found in {src_gguf}")
        if len(payload) != tmap[name]["nbytes"]:
            raise ValueError(f"Patch size mismatch for {name}: {len(payload)} != {tmap[name]['nbytes']}")

    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_gguf.with_name(dst_gguf.name + ".part")
    # 1. Exact streaming copy of entire source GGUF (preserves header, KV, alignment, all untouched tensors 100%)
    with src_gguf.open("rb") as sf, tmp_path.open("wb") as df:
        while True:
            chunk = sf.read(_COPY_CHUNK)
            if not chunk:
                break
            df.write(chunk)
        df.flush()
    # 2. In-place overwrite of ONLY the calibrated head tensors in the new staging file
    with tmp_path.open("r+b") as df:
        for name, payload in patches.items():
            df.seek(tmap[name]["abs_off"])
            df.write(payload)
        df.flush()
    os.replace(tmp_path, dst_gguf)
    return {
        "src_gguf": str(src_gguf),
        "dst_gguf": str(dst_gguf),
        "dst_bytes": dst_gguf.stat().st_size,
        "patched_tensors": sorted(patches.keys()),
    }


def find_quant_exe(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None
    root = _resolve_repo_root()
    for sub in ("build", "build_258v", "build-release", "."):
        for nm in ("architec-ds4-quant.exe", "architec-ds4-quant"):
            p = root / sub / nm
            if p.is_file():
                return p
    return None


def fit_dspark_head_cpp(
    quant_exe: Path,
    trace_path: Path,
    src_gguf: Path,
    meta: dict,
    *,
    mode: str = "both",
    ascii_mask: bytes | None = None,
    lambda_conf: float = 1.0,
    lambda_markov_ja: float = 0.5,
    lambda_markov_ascii: float = 5.0,
    epochs_markov: int = 25,
    epochs_conf: int = 120,
    threads: int = 0,
) -> tuple[dict[str, bytes], dict]:
    tmap = {t["name"]: t for t in meta["tensors"]}
    t_conf = tmap["conf_proj.weight"]
    t_w1 = tmap["markov_w1.weight"]
    t_w2 = tmap["markov_w2.weight"]
    R = int(t_w1["dims"][0])
    V = int(t_w1["dims"][1])
    D = int(t_conf["dims"][0]) - R

    with tempfile.TemporaryDirectory(prefix="ds4_dspark_fit_") as td:
        tdir = Path(td)
        mask_path = tdir / "ascii_mask.u8"
        mask_bytes = ascii_mask if (ascii_mask and len(ascii_mask) == V) else bytes(V)
        mask_path.write_bytes(mask_bytes)

        cmd = [
            str(quant_exe),
            "--calib-dspark-head",
            "--trace", str(trace_path),
            "--in", str(src_gguf),
            "--out", str(tdir),
            "--mode", mode,
            "--conf-off", str(t_conf["abs_off"]),
            "--w1-off", str(t_w1["abs_off"]),
            "--w2-off", str(t_w2["abs_off"]),
            "--d-model", str(D),
            "--rank", str(R),
            "--vocab", str(V),
            "--ascii-mask", str(mask_path),
            "--lambda-conf", f"{lambda_conf:.6g}",
            "--lambda-markov-ja", f"{lambda_markov_ja:.6g}",
            "--lambda-markov-ascii", f"{lambda_markov_ascii:.6g}",
            "--epochs-markov", str(epochs_markov),
            "--epochs-conf", str(epochs_conf),
        ]
        if threads > 0:
            cmd += ["--threads", str(threads)]

        qenv = os.environ.copy()
        if os.name == "nt":
            for cand in (
                r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
                r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\windows\bin",
                r"C:\Program Files\Intel\oneAPI\compiler\latest\bin",
            ):
                if os.path.isdir(cand) and cand not in qenv.get("PATH", ""):
                    qenv["PATH"] = cand + os.pathsep + qenv.get("PATH", "")

        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=qenv)
        if proc.returncode != 0:
            raise RuntimeError(f"architec-ds4-quant --calib-dspark-head failed (rc={proc.returncode}): {proc.stderr}")
        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
        patches: dict[str, bytes] = {}
        if mode != "markov_only":
            patches["conf_proj.weight"] = (tdir / "conf_proj.f32").read_bytes()
        if mode in ("both", "markov_only"):
            patches["markov_w1.weight"] = (tdir / "markov_w1.bf16").read_bytes()
            patches["markov_w2.weight"] = (tdir / "markov_w2.bf16").read_bytes()
        return patches, metrics


def collect_trace_via_serve(
    ds4_exe: Path,
    pack_dir: Path,
    dspark_gguf: Path,
    trace_out: Path,
    tokenizer_dir: Path,
    *,
    mirror_experts: str = "",
    engram_gguf: str = "",
    expert_profile: str = "",
    l2_gb: float = 38.0,
    vram_reserve_gb: float = 1.2,
    steps_per_prompt: int = 128,
    limit: int | None = None,
) -> dict:
    seqs = build_token_sequences(tokenizer_dir, thinking=False, limit=limit)
    trace_out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="ds4_dspark_trace_") as td:
        tdir = Path(td)
        cmd = [
            str(ds4_exe),
            "--serve",
            "--pack-dir", str(pack_dir),
            "--dspark-gguf", str(dspark_gguf),
            "--dspark-p-min", "0.0",
            "--dspark-tree-mode", "off",
            "--dspark-tree-gear-policy", "off",
            "--dspark-experts-tier", "auto",
            "--l2-gb", f"{l2_gb:.1f}",
            "--vram-reserve-gb", f"{vram_reserve_gb:.1f}",
            "--max-ctx", "32768",
            "--dump-dspark-calib", str(trace_out),
        ]
        if mirror_experts:
            cmd += ["--mirror-experts", mirror_experts]
        if engram_gguf:
            cmd += ["--engram-gguf", engram_gguf]
        if expert_profile:
            cmd += ["--expert-profile", expert_profile]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        ready = False
        for line in proc.stdout:
            if line.strip().startswith("READY"):
                ready = True
                break
        if not ready:
            err_txt = proc.stderr.read() if proc.stderr else ""
            proc.kill()
            raise RuntimeError(f"architec-ds4 --serve failed to become READY: {err_txt[-1500:]}")

        ran = 0
        for pid, ids in seqs:
            tf = tdir / f"{pid}.txt"
            jf = tdir / f"{pid}.json"
            tf.write_text(" ".join(str(x) for x in ids) + "\n", encoding="utf-8")
            proc.stdin.write(
                f"BENCH_RUN steps={steps_per_prompt} temp=0.0 dspark=1 tok_file={tf} out_json={jf}\n"
            )
            proc.stdin.flush()
            ok = False
            for line in proc.stdout:
                ls = line.strip()
                if ls.startswith("OK "):
                    ok = True
                    break
                if ls.startswith("ERR "):
                    raise RuntimeError(f"BENCH_RUN failed on {pid}: {ls}")
            if not ok:
                raise RuntimeError(f"EOF waiting for BENCH_RUN on {pid}")
            ran += 1
            print(f"[calibrate_dspark_ja_head] trace ({ran}/{len(seqs)}) {pid} done", flush=True)

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)

    th = read_trace_header(trace_out)
    th["prompts_run"] = len(seqs)
    th["elapsed_s"] = round(time.monotonic() - t0, 2)
    return th


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Phase XT-11B: DSpark Markov Bigram & Confidence Head Japanese Self-Distillation Calibrator."
    )
    ap.add_argument("--src-gguf", default="", help="Source DSpark GGUF path (read-only)")
    ap.add_argument("--dst-gguf", default="", help="Output calibrated DSpark GGUF path (must differ from --src-gguf)")
    ap.add_argument("--trace", default="", help="DS4C trace .bin path (read if --fit-only, written otherwise)")
    ap.add_argument("--fit-only", action="store_true", help="Skip GPU trace collection and fit directly from --trace")
    ap.add_argument("--collect-only", action="store_true", help="Only collect --trace from GPU without writing GGUF")
    ap.add_argument("--mode", choices=["conf_only", "markov_only", "both"], default="both", help="Which head tensors to calibrate")
    ap.add_argument("--ds4-exe", default="", help="Path to architec-ds4.exe (for trace collection)")
    ap.add_argument("--quant-exe", default="", help="Path to architec-ds4-quant.exe (C++20 multi-threaded solver)")
    ap.add_argument("--pack-dir", default="", help="Path to DS4 pack directory")
    ap.add_argument("--tokenizer", default="", help="Tokenizer directory (default: <pack-dir>/tokenizer)")
    ap.add_argument("--mirror-experts", default="")
    ap.add_argument("--engram-gguf", default="")
    ap.add_argument("--expert-profile", default="")
    ap.add_argument("--l2-gb", type=float, default=38.0)
    ap.add_argument("--steps-per-prompt", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lambda-conf", type=float, default=1.0)
    ap.add_argument("--lambda-markov-ja", type=float, default=0.5)
    ap.add_argument("--lambda-markov-ascii", type=float, default=5.0)
    ap.add_argument("--epochs-markov", type=int, default=25)
    ap.add_argument("--epochs-conf", type=int, default=120)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--dry-run", action="store_true", help="Validate 40-prompt corpus without GPU/GGUF I/O")
    args = ap.parse_args(argv)

    if args.dry_run:
        prompts = DSPARK_CALIB_PROMPTS[: args.limit] if args.limit else DSPARK_CALIB_PROMPTS
        summary = {
            "origin": "own (ArcHitecture)",
            "tool": "tools/calibrate_ds4_dspark_ja_head.py",
            "prompt_count": len(prompts),
            "prompt_ids": [pid for pid, _ in prompts],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    tok_dir = Path(args.tokenizer) if args.tokenizer else (Path(args.pack_dir) / "tokenizer" if args.pack_dir else None)
    trace_path = Path(args.trace) if args.trace else None

    result: dict = {"tool": "tools/calibrate_ds4_dspark_ja_head.py", "mode": args.mode}
    if not args.fit_only:
        if not args.ds4_exe or not args.pack_dir or not args.src_gguf or not trace_path or not tok_dir:
            ap.error("--ds4-exe, --pack-dir, --src-gguf, --trace are required unless --fit-only or --dry-run")
        result["trace"] = collect_trace_via_serve(
            Path(args.ds4_exe),
            Path(args.pack_dir),
            Path(args.src_gguf),
            trace_path,
            tok_dir,
            mirror_experts=args.mirror_experts,
            engram_gguf=args.engram_gguf,
            expert_profile=args.expert_profile,
            l2_gb=args.l2_gb,
            steps_per_prompt=args.steps_per_prompt,
            limit=args.limit,
        )
        if args.collect_only:
            txt = json.dumps(result, ensure_ascii=False, indent=2)
            if args.out_json:
                Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
            print(txt, flush=True)
            return 0

    if not args.src_gguf or not args.dst_gguf or not trace_path:
        ap.error("--src-gguf, --dst-gguf, and --trace are required for fitting")

    src_gguf = Path(args.src_gguf)
    dst_gguf = Path(args.dst_gguf)
    meta = parse_gguf_raw(src_gguf)
    tmap = {t["name"]: t for t in meta["tensors"]}
    V = int(tmap["markov_w1.weight"]["dims"][1])
    ascii_mask = build_ascii_token_mask(tok_dir, V)

    qexe = find_quant_exe(Path(args.quant_exe) if args.quant_exe else None)
    if qexe is not None:
        patches, fit_m = fit_dspark_head_cpp(
            qexe,
            trace_path,
            src_gguf,
            meta,
            mode=args.mode,
            ascii_mask=ascii_mask,
            lambda_conf=args.lambda_conf,
            lambda_markov_ja=args.lambda_markov_ja,
            lambda_markov_ascii=args.lambda_markov_ascii,
            epochs_markov=args.epochs_markov,
            epochs_conf=args.epochs_conf,
            threads=args.threads,
        )
    else:
        patches, fit_m = fit_dspark_head_pure_python(
            trace_path,
            src_gguf,
            meta,
            mode=args.mode,
            ascii_mask=ascii_mask,
            lambda_conf=args.lambda_conf,
            lambda_markov_ja=args.lambda_markov_ja,
            lambda_markov_ascii=args.lambda_markov_ascii,
            epochs_markov=args.epochs_markov,
            epochs_conf=args.epochs_conf,
        )

    io_m = write_patched_gguf(src_gguf, dst_gguf, meta, patches)
    result["fit"] = fit_m
    result["output"] = io_m
    txt = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
    print(txt, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
