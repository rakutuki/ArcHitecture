<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — 実測ベンチマーク結果（v1.18.0）

[English](BENCHMARKS.md) | **日本語**

本ドキュメントに掲載するすべての数値は、実機上での統一計測および交互交差測定（床平均比較）による一次実測データです。全 5 推論エンジン・全系統（`ArcHitecture-H` / `L` / `F` / `F-loop` / `S` / `M5` / `MG` / `X`）の起動速度・メモリ常駐・推論速度・品質・ランタイム制御・マルチモーダル性能を網羅しています。

## 1. 計測環境と計測規律

### 1.1 基準実機

| 項目 | Desktop dGPU 基準機（`H` / `L` / `F` / `F-loop` / `M5` / `MG` / `X`） | Laptop 32 GB UMA 基準機（デュアル主力 `S` ＆ `MG`） |
|---|---|---|
| OS | Windows 11 24H2（x64） | Windows 11 24H2（x64） |
| CPU | AMD Zen 5（16C/32T、実行時 AVX-512 自動選択） | Intel Core Ultra 7 258V（8C/8T、AVX2 + AVX-VNNI） |
| メモリ | 64 GB DDR5-5600（実効 61.6 GiB） | 32 GB LPDDR5X-8533 統合メモリ（実効 31.52 GiB UMA） |
| GPU | Intel Arc Pro B70 32 GB（Xe2 BMG-G31） | Intel Arc 140V 統合 GPU（共有上限 18 GB 既定 ／ **24 GB 拡張設定対応**） |
| 電力枠 | 据え置きデスクトップ（電力上限なし） | PL1 17W 定常 / PL2 バースト |
| 配布バイナリ | 汎用単一バイナリ（`generic-x86_64-v3`、同梱 DLL 0、`static_dxgi=False`、汎用 `.obj` への AVX-512 混入 0 件） | 同一の汎用単一バイナリ（`generic-x86_64-v3`） |

省 RAM・省 VRAM スケーリングの検証では、32 GB RAM 構成は制御されたホスト RAM バルーン実測、10〜24 GB VRAM 構成は `--vram-budget-mib` ハード上限による Intel Arc B570（10 GB）〜Arc Pro B60（24 GB）模擬実測を用いています。

### 1.2 計測規律・起動速度 3 指標・継承データの扱い

- **床平均比較（ジッタ抑制）**: Windows WDDM 上の初回起動・キャッシュ揺らぎを排除するため、反復計測では最良値から 1% 許容幅以内の試行平均（床平均）を採用し、機能オン／オフ比較は同一条件の交互交差測定で評価しています。
- **起動速度 3 指標の定義（`v1.11.0` 配布バイナリ統一実測）**:
  - **Warm Engine Init（ms）**: ファイルキャッシュ温存状態で 3 回起動し、エンジン起動ログの初期化合計時間（`startup_timing_ms` 合計）から算出した床平均。
  - **Warm API Ready（s）**: 同条件でサーバー起動から `GET /health` が `loaded=true` を返すまでの所要時間（括弧内は初回 1 トークン応答完了までの所要時間）。
  - **Cold 初回 API Ready（s、参考値）**: OS の Standby List を明示的にパージした直後の 1 回起動における `GET /health` 応答までの所要時間（ストレージ読み込みを含む実運用コールド起動の目安）。
- **継承データおよび参考値の扱い**:
  - 推論カーネル同一性が検証された長尺・多問ベンチマーク（64K〜252K 長文脈、300 問日本語純度、24 問推論、6,000〜6,400 トークン耐久、4 並列スループット等）は、同一プリセットの既存一次実測値を本表へ継承しています。
  - 当該プリセット単体での実測が存在しない項目に限り、同系エンジン・同系モデルの他プリセット実測値をセル内に `参考（同系 F 実測: ...）` のように明示して併記しています（当該プリセット実測とは厳密に区別しています）。

## 2. 全系統・全 5 推論エンジン横断総括比較（`v1.18.0` 確定実測）

### 2.0 `v1.18.0` 全系統最新ヘッドライン比較（Desktop B70 ＆ Laptop 258V 32 GB UMA）

| 系統 / プロファイル | 対象モデル・量子化 | バイナリ（確定版） | 基準環境 | 常駐枠 / メモリ指標 | 最新代表 Decode 速度（一次実測） | 主な強化（`v1.16.3〜v1.18.0`） |
|---|---|---|---|---|---|---|
| **`ArcHitecture-H`** | `Qwen3.8-Flash-Next` (`UD-IQ4_XS`) | `architec.exe` (`core-1.14.0`) | B70 32 GB + 64 GB | `9,332〜9,355` 枠 / 空き `1,103 MiB` | 加重 **`80.88 tok/s`**（`+33.60%` vs 旧 `60.54`；32K 交差 `81.8` / 252K `76.8`） | `partial_resident_cold` 適応窓（CPU 待ち `49%→30%`）、`EvictionGuard` |
| **`ArcHitecture-L`** | `Qwen3.8 Gyro-M` (`TQ2_0`) | `architec.exe` (`core-1.14.0`) | B70 32 GB + 32 GB | `18,966` 枠 / 空き `980 MiB` | 4K `80.4` / 83K **`74.0 tok/s`** | `low-ram-32g` 128K 省 DRAM 安定運用、`EvictionGuard` |
| **`ArcHitecture-F`** | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | `architec-q4.exe` (`q4-1.12.0`) | B70 32 GB（10〜24 GB 可） | `10,240/10,240` 全常駐 / 空き `7.4 GiB` | 加重 **`142.05 tok/s`**（4 並列 64K `209.20` / 3 並列 128K `211.22`） | `dgpu_all_resident` 適応窓既定化、Direct-I/O `blk.40` MTP、`EvictionGuard` |
| **`ArcHitecture-F-loop`** | `Qwen4-35B-A3B` + Loop | `architec-q4.exe` (`q4-1.12.0`) | B70 32 GB | `10,240/10,240` 全常駐 / 1×KV | 単発 **`102.6`** / 4 並列 **`138.1 tok/s`** | `Auto` Gear 1〜3 パス深思考、CVec `loop_pass==0` 保護 |
| **`ArcHitecture-S`（24GB 全常駐）** | `Qwen4-35B-A3B` (`UD-IQ4_XS`) | `architec-q4.exe` (`q4-1.12.0`) | 258V 32 GB UMA（24 GB 枠） | **`10,240/10,240`** `exec_res_` | ゼロ環境変数 **`22.50 tok/s`**（`+14.97%` vs `off 19.57`） | 動的 DXGI 24 GB 自動検出＋`ARCHI_HC_Q8` 自動還元＋`uma_all_resident` |
| **`ArcHitecture-S`（安全部分常駐）** | `Qwen4-35B-A3B` (`UD-IQ4_XS`) | `architec-q4.exe` (`q4-1.12.0`) | 258V 32 GB UMA（アプリ稼働中） | `7,025〜7,413` 枠 / `min avail >= 3.11 GiB` | **`17.47〜18.48 tok/s`**（旧既定 `8.17` 比 **`+114%〜+126%`**、PL2 最大 `31.2`） | 4 層 UMA RAM 安全ガード（フリーズ 0、`graph_res=3,072 MiB`） |
| **`ArcHitecture-M5`** | `Mistral 5 Nano` (`95B-A7B MXFP4`) | `architec-m5.exe` (`m5-1.17.0`) | B70 32 GB + 64 GB（実使用 13–26 GB） | `L1=8,038` / 空き `1,363 MiB` / `w_bf16=0 B` | `ja_prose` **`82.32`** / Creative **`74.12`** / `tool_json` **`66.08`** / 8 条件平均 **`66.00 tok/s`**（`+11.80%`） | Phase M5-XT：ゼロスクラッチ FP8 XMX Prefill、`WG=16 R2` Verify、4-Gear、Greedy `52/52`、`EvictionGuard` |
| **`ArcHitecture-MG`（B70）** | `Muse Glimmer 1.5 30B`（`UD-Q4_K_XL` / `IQ3_XXS`） | `architec-mg.exe` (`mg-1.16.4`) | B70 32 GB | 空き `11,303 MiB` (`Q4`) / `21,902 MiB` (`IQ3`) | `Q4_K_XL`: W2 **`169.03`** / W1 **`97.11`**<br/>`IQ3_XXS`: W2 **`79.21`** / W1 **`44.67 tok/s`** | Phase MG-6/6.1：純 MIT GSQ-RCO 全 15 型 SLM `KC=128 GRF-128` XMX＋DFlash `Q6_K` XMX、スピル `0 B` |
| **`ArcHitecture-MG`（258V UMA）** | `Muse Glimmer 1.5 30B` (`GSQ-RCO-IQ3_XXS`) | `architec-mg.exe` (`mg-1.16.4`) | 258V 32 GB UMA（18/24 GB 枠） | WorkingSet **`11.791 GiB`**（`-9.2 GiB`） / オンデマンド Vision `0 B` 解放 | PL1 W2 **`17.83`** / W1 **`9.57`** / 4K Prefill **`51.80 tok/s`** | 258V 部分 `MapViewOfFile` 二重常駐解消、オンデマンド Vision、`S ⇄ MG` デュアル主力 |
| **`ArcHitecture-X`** | `DeepSeek-V4.1` (`748B UD-IQ1_S + MXFP8`) | `architec-ds4.exe` (`ds4-1.16.3`) | B70 32 GB + 64 GB + Dual-NVMe | `L1=2,607〜2,629` 枠 / `Ds4XmxScratch=4 MiB`（`-172 MiB`） | 固定 L1 4-Gear：`json 19.06` / `cpp 18.73` / `ja_en 9.28`（平均 `15.69`）；動的 L1：`json 20.67` / `cpp 19.47` / `ja_en 11.52 tok/s` | Phase XT-9：Zero-Scratch XMX Prefill、FP32 `WG=16` Verify `320/320`、4-Gear `480/480`、5120d CVec、`developer` ロール |

### 2.1 Qwen 系 5 プリセット統一比較（基準条件）

| 項目 | `ArcHitecture-H` | `ArcHitecture-L` | `ArcHitecture-F` | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|
| 対象モデル | `Qwen3.8-Flash-Next` (`UD-IQ4_XS` + 51B Engram `IQ4_NL`) | `Qwen3.8-Flash-Next` `Gyro-M` (`TQ2_0` + 51B Engram `Q8_0`) | `Qwen4-35B-A3B` (`UD-Q4_K_XL` + `engram-Q8_0`) | `Qwen4-35B-A3B` (`UD-Q4_K_XL` + `engram-Q8_0` + Loop) | `Qwen4-35B-A3B` (`UD-IQ4_XS` + 同梱 `engram-IQ4_NL`) |
| バイナリ（サイズ） | `architec.exe` (`28.78 MiB`) | `architec.exe` (`28.78 MiB`) | `architec-q4.exe` (`29.65 MiB`) | `architec-q4.exe` (`29.65 MiB`) | `architec-q4.exe` (`29.65 MiB`) |
| 基準環境 | 64 GB RAM + B70 32 GB | 32 GB RAM 模擬 + B70 32 GB | 64 GB / 32 GB RAM + B70 32 GB | 64 GB / 32 GB RAM + B70 32 GB | Core Ultra 7 258V 32 GB UMA |
| 既定コンテキスト / KV | 252K（最大 252K） / `int8` | 128K / `int8` | 64K（最大 252K） / `int8` | 64K（最大 252K） / `int8` | 32K（64K 対応） / `int8` |
| Warm Engine Init | `3,645.0 ms` | `4,896.5 ms` | `3,191.1 ms` | `3,263.7 ms` | `6,850.8 ms` |
| Warm API Ready（初回 tok 込） | `4.37 s`（`4.73 s`） | `5.62 s`（`5.90 s`） | `3.82 s`（`3.95 s`） | `3.83 s`（`4.06 s`） | `7.68 s`（`8.56 s`） |
| Cold API Ready 参考値（初回 tok 込） | `11.23 s`（`12.39 s`） | `13.78 s`（`14.96 s`） | `10.97 s`（`11.24 s`） | `11.22 s`（`11.48 s`） | `10.61 s`（`11.52 s`） |
| 常駐エキスパート枠（既定 ctx） | `9,354〜9,355` 枠 | `18,965〜18,967` 枠 | `10,240` 枠（全常駐） | `10,240` 枠（全常駐） | `6,509〜7,752` 枠（L1 UMA） |
| 空き VRAM / 起動後空き RAM | `1,101 MiB` / `43.0〜43.3 GiB` | `980〜981 MiB` / 32 GB 模擬最小 `1.44 GiB` | `7,574〜7,575 MiB` / `47.1〜48.2 GiB` | `7,574 MiB` / `47.1〜48.1 GiB` | UMA 共有 / `3.17〜4.25 GiB` |
| 代表 Decode 速度 | `81.8 tok/s`（32K） / `76.8 tok/s`（252K） | `80.4 tok/s`（4K） / `74.0 tok/s`（83K） | `141.3〜148.0 tok/s`（短文〜64K） | `102.6 tok/s`（短文 Auto） / `106.4 tok/s`（32K） | PL1 17W 定常 `21.55 tok/s`（純 `24.33`） / PL2 純 `28.2〜31.6 tok/s` |

### 2.2 コンテキスト長別 Cold Prefill TTFT・Decode・並列スループット比較

| 指標 | `ArcHitecture-H` | `ArcHitecture-L` | `ArcHitecture-F` | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|
| Cold Prefill TTFT（短文 / 4K） | `0.64 s`（短文） | `2.92 s`（4K） | `0.22 s`（短文） | `0.29 s`（短文） | `6.32 s`（1K） / `15.83 s`（4K） |
| Cold Prefill TTFT（8K / 16K） | — | — | — | — | `28.22 s`（8K） / `58.78 s`（16K） |
| Cold Prefill TTFT（32K / 64K） | `13.77 s`（32K 交差） / `20.82 s`（64K） | `14.38 s`（32K） / `40.97 s`（83K） | `11.59 s` / `15.22 s` | `11.67 s` / `15.16 s` | — |
| Cold Prefill TTFT（128K / 252K） | `35.19 s` / `73.63 s`（252K 交差 `86.48 s`） | 参考（同系 H 実測: `35.19 s` / `73.63 s`） | `28.48 s` / `62.12 s` | `28.50 s` / `61.37 s` | — |
| 単発 Decode（32K / 64K） | `66.8`（交差 `81.8`） / `43.3 tok/s` | `74.0 tok/s`（83K） | `144.2` / `148.0 tok/s` | `106.4` / `78.5 tok/s` | PL1 定常 `21.55 tok/s`（32K 既定） |
| 単発 Decode（128K / 252K） | `33.6` / `36.6`（交差 `76.8`）`tok/s` | `74.0 tok/s`（128K 枠・83K 入力） | `103.8` / `106.8 tok/s` | `71.2` / `78.3 tok/s` | — |
| MTP 受理率 / 加速倍率 | `59.6〜61.9%` / 参考（同系 F 実測: `1.50×`） | `44.5%` / 参考（同系 F 実測: `1.50×`） | `58.5%` / `1.50×`（`+50.29%`） | `69.5%` / 参考（同系 F 実測: `1.50×`） | `72.44%` / `1.27×`（decode `1.268×`） |
| 64K 4 並列 / 128K 3 並列 | `29.58` / `80.42 tok/s`（1 枠逐次） | 参考（同系 H 実測: `29.58` / `80.42 tok/s` 逐次） | `209.20`（4 枠） / `211.22 tok/s`（3 枠） | `138.09`（4 枠） / `139.98 tok/s`（3 枠） | 単枠連続 PL1 `18.93〜20.35` / PL2 `28.2〜31.6 tok/s` |

### 2.3 品質・エージェント契約・7 軸対称評価サマリと選定ガイド

| 指標 | `ArcHitecture-H` | `ArcHitecture-L` | `ArcHitecture-F` | `ArcHitecture-F-loop` | `ArcHitecture-S` |
|---|---|---|---|---|---|
| 日本語 300 問 実質異言語混入 | `0/300 (0.00%)` | 参考（同系 H 実測: `0/300`；L 品質ゲート日本語 5 問 PASS） | `5/300 (1.67%)`（LG v2 高温思考 `0/300`） | `8/300 (2.67%)`（LG v2 参考: 同系 F `10.0%` / 120 問） | 6,400 tok 非 JIS/ハングル/置換文字 `0`、Rank-2 12 問 `0/12` |
| 外国語 27 問 正常応答率 | `19/27 (70.4%)` | 参考（同系 H 実測: `19/27`） | `23/27 (85.2%)`（自動解除 `27/27`） | `23/27 (85.2%)` | `23/27 (85.2%)` |
| 推論 24 問（`low` / `high`） | `58.33%` / `45.83%` | 参考（同系 H 実測: `58.33%` / `45.83%`） | `50.00%` / `41.67%` | `45.83%` / `50.00%`（完答 `92.3%`） | 参考（同系 F 実測: `50.00%` / `41.67%`） |
| 長文出力安定性（`word4` / 無限ループ） | 6,000 tok `0.9475` / `0` | 8,706 tok 完走；参考（同系 H 実測: `0.9475` / `0`） | 6,000 tok `0.9633` / `0`（LG v2 6,400 tok `0.9916`） | 6,000 tok `0.9548` / `0` | 6,400 tok `0.9895〜1.0000` / `0` |
| Smoke / Vision / 厳格 JSON | `5/5` / `6/6` / `6/6 (100%)` | `5/5` / 実画像 PASS / 参考（同系 H 実測: `100%`） | `5/5` / `6/6` / `6/6 (100%)` | `5/5` / `6/6` / `6/6 (100%)` | `5/5`（`jinja2` 有効時） / 実画像 PASS / `2/2 (100%)` |
| Tool Calling | `8/8 (100%)` | ツール呼出 PASS（品質ゲート） | `7/8 (87.5%)`（標準 6 問 `6/6`） | `7/8 (87.5%)` | Smoke `2/2`・標準 6 問 `6/6 (100%)`（`jinja2` 有効時） |
| Rank-2 Control Vector Graph 再キャプチャ | `0 回` | `0 回` | `0 回`（交互 `-0.41%`〜`+2.92%`） | `0 回` | `0 回`（交互 PL1 `-0.24%`） |

Desktop B70 上で `H` / `F` / `F-loop` を同一プロンプト・シード・MTP ON 条件で 7 軸比較した正規化スコア（0〜100 点・事前固定重み）は以下のとおりです。

| 評価軸 | 重み | `H`（既定） | `F`（高速・並列） | `F-loop`（深思考） | 首位 |
|---|---:|---:|---:|---:|---|
| 1. 速度・Wall-Clock・並列スループット | 20% | `45.02` | `100.00` | `74.11` | `F` |
| 2. 推論・コード・数学（24 問 × `low`/`high`） | 25% | `52.08` | `45.84` | `47.91` | `H`（`high` 単独は `F-loop`） |
| 3. 日本語品質・多言語安定性 | 15% | `83.56` | `68.09` | `58.09` | `H` |
| 4. 長文脈耐性（32K〜252K） | 15% | `72.92` | `77.92` | `72.92` | `F` |
| 5. エージェント実務契約（Tool / JSON / Vision / Smoke） | 10% | `100.00` | `96.88` | `96.88` | `H` |
| 6. 長出力崩壊耐性（6,000 tok `temp=0`） | 5% | `96.97` | `97.94` | `97.34` | `F`（全 3 モデル PASS） |
| 7. メモリ余力・ゼロクラッシュ安定性 | 10% | `70.90` | `93.03` | `92.98` | `F`（`F-loop` 僅差） |
| 総合バランススコア | 100% | `67.43` | `77.25` | `70.30` | `F`（品質 3 本柱全首位は `H`） |

**用途別選定ガイド**

- **日本語の自然さ・エージェント信頼性・252K 長文を最優先（64 GB RAM + 32 GB VRAM）**: **`ArcHitecture-H`**（既定プロファイル；`v1.17.1` 適応窓で加重 `80.88 tok/s`）
- **最大級 748B 知識量・難問推論（64 GB RAM + 32 GB VRAM + Dual-NVMe）**: **`ArcHitecture-X`**（Phase XT-9、`architec-ds4-1.16.3`）
- **省 RAM 64 GB 機での高効率 95B-A7B 思考・創作（テキスト専用）**: **`ArcHitecture-M5`**（Phase M5-XT、`ja_prose 82.32` / Creative `74.12 tok/s`）
- **30B Dense ＋ 高精度内蔵 Vision（`ViT-G/14`）＋ 超高速 DFlash-2（B70 32 GB）**: **`ArcHitecture-MG`**（`UD-Q4_K_XL` W2 `169.03` / W1 `97.11 tok/s`）
- **32 GB RAM 環境で Qwen3.8 を 128K 運用（32 GB VRAM）**: **`ArcHitecture-L`**（Windows ページファイル 32 GB 以上）
- **最高速度・複数同時リクエスト並列処理・10〜24 GB VRAM 機**: **`ArcHitecture-F`**（加重 `142.05 tok/s`、64K 4 並列 `209.20 tok/s`）
- **数学・アルゴリズムなど難問での深い思考（1×KV 省メモリ）**: **`ArcHitecture-F-loop`**（`high` 推論 `50.00%`、完答正答率 `92.3%`）
- **32 GB 統合メモリノート PC（Core Ultra 7 258V / Arc 140V）デュアル主力運用**:
  - 高速テキスト・64K・`--ephemeral` 機密運用：**`ArcHitecture-S`**（24 GB 枠ゼロ環境変数全常駐 `22.50 tok/s`・4 層安全ガード）
  - マルチモーダル Vision＋30B Dense：**`ArcHitecture-MG`（`GSQ-RCO-IQ3_XXS`）**（WorkingSet `11.79 GiB`・W2 `17.83 tok/s`・オンデマンド Vision `0 B` 解放）

## 3. `ArcHitecture-H`（`Qwen3.8-Flash-Next`, 64 GB RAM + B70 32 GB）

### 3.1 共通 12 項目スコアカード

| 項目 | 実測値・仕様 |
|---|---|
| 1. モデル・バイナリ | `Qwen3.8-Flash-Next UD-IQ4_XS` + 同梱 51B Engram `IQ4_NL` / `architec.exe` (`30,179,328 B` / `28.78 MiB`) |
| 2. 機材・電力枠 | Desktop 64 GB RAM + Intel Arc Pro B70 32 GB（電力上限なし） |
| 3. コンテキスト・KV | 既定 252K（最大 252K）、KV `int8`；長文脈精度 32K/64K/128K `75.0%`、252K `66.7%` |
| 4. 起動速度（`v1.11.0`） | Warm Engine Init `3,645.0 ms`、Warm API Ready `4.37 s`（初回 tok 込 `4.73 s`）、Cold API Ready 参考値 `11.23 s`（初回 tok 込 `12.39 s`） |
| 5. メモリ常駐 | 常駐エキスパート枠 `9,354〜9,355` 枠（252K 既定）、空き VRAM `1,101 MiB`、起動後空き RAM `42.96〜43.35 GiB`、ピーク Private `37.38 GiB` |
| 6. Cold Prefill TTFT | 短文 `0.64 s`、32K `13.77 s`（交差測定）、64K `20.82 s`、128K `35.19 s`、252K `73.63 s`（交差測定 `86.48 s`） |
| 7. 単発 Decode 速度 | 32K 交差床 `81.8 tok/s`、252K 交差床 `76.8 tok/s`（7 軸統一条件床：短文 `43.62`、32K `66.78`、64K `43.27`、128K `33.59`、252K `36.62 tok/s`） |
| 8. MTP 受理率・加速倍率 | 受理率 `59.57〜60.0%`（`v1.11.0` 実測）、32K `61.9%` / 252K `59.3%`；加速倍率：参考（同系 F 実測: `1.50×`） |
| 9. 並列・熱スループット | 1 スロット逐次設計（64K 逐次 `29.58 tok/s`、128K 逐次 `80.42 tok/s`） |
| 10. 長文出力・安定性 | 6,000 tok `temp=0`：`word4=0.9475`、無限ループ `0`、`71.62 tok/s`；連続負荷クラッシュ `0` / 5xx `0` / Graph 警告 `0` |
| 11. 日本語純度・推論 | 日本語 300 問実質混入 `0/300 (0.00%)`、高温思考 30 問 `0/30`、`</think>` 露出 `0/330`、外国語 27 問 `19/27`；推論 24 問 `low 58.33% (14/24)` / `high 45.83% (11/24)` |
| 12. エージェント契約・Rank-2 影響 | Smoke `5/5`、実画像 Vision `6/6`、Tool Calling `8/8 (100%)`、厳格 JSON `6/6 (100%)`；Rank-2 実行時 Graph 再キャプチャ `0 回`（カーネル速度影響の正本は 8.1 節参照） |

### 3.2 `UD-IQ4_XS` vs `IQ3_S` 詳細（`spec=4`, `kv=int8`）

| 指標 | `UD-IQ4_XS`（32K / 252K） | `IQ3_S`（32K / 252K） |
|---|---|---|
| Cold Prefill（交差平均） | `13.77 s` / `86.48 s` | `12.85 s` / `83.19 s` |
| Decode（交差床） | `81.8 tok/s` / `76.8 tok/s` | `82.3 tok/s` / `77〜80 tok/s` |
| 自作 GPU カーネル比率（`R_all`） | `97.0%` / `98.3%` | `97.0%` / `98.4%` |
| 常駐エキスパート枠 / 空き VRAM | `9,330〜9,355` 枠 / 約 `1,101 MiB` | `11,513` 枠 / 約 `1,030 MiB` |
| 32K / 252K 教師強制パリティ | 0-ULP 完全一致 | 0-ULP 完全一致 |

### 3.3 `v1.17.1` `partial_resident_cold` MTP 適応窓ヒステリシス実測（B70 32 GB, `UD-IQ4_XS`, 252K）

`--spec 4 --mtp rt --max-context 262144 --spec-min-p 0.70`（L1 `9,332` 枠, 4 プロンプト × 192 tok = 768 tok）での B70 実機 A/B 比較（MTP-OFF 時は `v1.17.0` 比 2/2 決定論完全一致を確認済み）：

| Arm | プロファイル / 状態 | `ja_tech` | `py_algo` | `cpp_design` | `json_spec` | 平均 `tok/s` | **加重 `tok/s`** | vs `v1.17.0` | CPU プール（コールド待ち）占有率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1.17.0` 既存固定窓 | 固定窓 | `57.61` | `51.47` | `60.18` | `78.95` | `62.05` | **`60.54`** | 基準 | **`49%`** |
| `v1.17.1` (`--mtp-adaptive-window off`) | `partial_resident_cold` (`active=0`) | `67.57` | `50.23` | `68.91` | `71.57` | `64.57` | **`63.30`** | `+4.56%` | `31%` |
| **`v1.17.1` (`--mtp-adaptive-window auto`, 既定)** | **`partial_resident_cold` (`active=1`)** | **`71.75`** | **`72.67`** | **`89.03`** | **`94.97`** | **`82.11`** | **`80.88`** | **`+33.60%`**（vs `off`: **`+27.77%`**） | **`30%`** |

## 4. `ArcHitecture-L`（`Qwen3.8-Flash-Next Gyro-M`, 32 GB RAM + B70 32 GB）

### 4.1 共通 12 項目スコアカード

| 項目 | 実測値・仕様 |
|---|---|
| 1. モデル・バイナリ | `Qwen3.8-Flash-Next Gyro-M`（`TQ2_0 / TQ2_T` + 51B Engram `Q8_0`） / `architec.exe` (`30,179,328 B` / `28.78 MiB`) |
| 2. 機材・電力枠 | Desktop 32 GB RAM 制限（バルーン模擬、ページファイル 32 GB 以上）+ Intel Arc Pro B70 32 GB |
| 3. コンテキスト・KV | 既定 128K（`ARCHI_LOW_RAM_PROFILE=1`）、KV `int8`；常駐枠 64K `19,793` / 128K `18,966` / 252K `17,308` 枠 |
| 4. 起動速度（`v1.11.0`） | Warm Engine Init `4,896.5 ms`、Warm API Ready `5.62 s`（初回 tok 込 `5.90 s`）、Cold API Ready 参考値 `13.78 s`（初回 tok 込 `14.96 s`） |
| 5. メモリ常駐 | 常駐エキスパート枠 `18,965〜18,967` 枠（128K）、空き VRAM `980〜981 MiB`；32 GB 模擬時の最小空き物理 RAM 64K `1.83 GiB` / 128K `1.44 GiB` / 252K `0.93 GiB`（仮想コミット 128K `40.48 GiB`） |
| 6. Cold Prefill TTFT | 4K `2.92 s`、32K `14.38 s`、83K `40.97 s`（32 GB 模擬 `pin0-c512`）；128K/252K：参考（同系 H 実測: `35.19 s` / `73.63 s`） |
| 7. 単発 Decode 速度 | 32 GB 模擬 4K `80.36 tok/s`、83K `74.01 tok/s`（64 GB 基準比 `90.5%`；自動プロファイル 4K `78.12` / 83K `67.87 tok/s`） |
| 8. MTP 受理率・加速倍率 | 受理率 `44.47%`（`v1.11.0` 実測）；加速倍率：参考（同系 F 実測: `1.50×`） |
| 9. 並列・熱スループット | 1 スロット逐次設計（品質ゲート通し `85.36 tok/s`）；64K/128K 逐次：参考（同系 H 実測: `29.58` / `80.42 tok/s`） |
| 10. 長文出力・安定性 | 品質ゲート合計 `8,706 tok` 全完走（クラッシュ 0）；6,000 tok 崩壊耐性：参考（同系 H 実測: `word4=0.9475` / ループ `0`） |
| 11. 日本語純度・推論 | 品質ゲート日本語 5 問合格；300 問純度・24 問推論：参考（同系 H 実測: 混入 `0/300`、推論 `low 58.33%` / `high 45.83%`） |
| 12. エージェント契約・Rank-2 影響 | Smoke `5/5`、実画像 Vision 検証 PASS、Tool Calling PASS；厳格 JSON：参考（同系 H 実測: `100%`）；Rank-2 実行時 Graph 再キャプチャ `0 回` |

### 4.2 32 GB 省 DRAM ＆ 10〜32 GB VRAM 下限マトリクス（`Gyro-M TQ2_0`, 128K）

| 仮想 VRAM / RAM | エキスパート枠 | 実消費 VRAM | 83K / 123K Decode 床 | 推奨度 |
|---|---:|---:|---:|---|
| 32 GB B70 / 32 GB RAM（`pin0-c512`） | `18,966` | 約 `30.8 GiB`（空き `980 MiB`） | `74.01 tok/s`（64 GB 比 `90.5%`） | 公式 `ArcHitecture-L` 既定（Smoke `5/5`） |
| 24 GB（B60 模擬）/ 32 GB RAM | `12,500` | `23.41 GiB` | `68.36 tok/s` | 実用域 |
| 16 GB（B50 模擬）/ 32 GB RAM | `5,900` | `15.39 GiB` | `64.45 tok/s` | `Gyro-M` 推奨 VRAM 下限 |
| 12 GB（B580 模擬）/ 32 GB RAM | `2,600` | `11.37 GiB` | `54.22 tok/s` | 条件付き（64K 推奨） |
| 10 GB（B570 模擬）/ 32 GB RAM | `1,000` | `9.43 GiB` | `43.58 tok/s` | `ArcHitecture-F`（`Qwen4-35B-A3B`）推奨 |

## 5. `ArcHitecture-F`（`Qwen4-35B-A3B`, 離散 GPU 高速・並列）

### 5.1 共通 12 項目スコアカード

| 項目 | 実測値・仕様 |
|---|---|
| 1. モデル・バイナリ | `Qwen4-35B-A3B UD-Q4_K_XL` + 単独 `engram-Q8_0`（`--ple-io direct`, `--loop-mode off`） / `architec-q4.exe` (`31,086,080 B` / `29.65 MiB`) |
| 2. 機材・電力枠 | Desktop 64 GB / 32 GB RAM + Intel Arc Pro B70 32 GB（10〜24 GB VRAM 模擬あり） |
| 3. コンテキスト・KV | 既定 64K（128K / 252K 対応）、KV `int8`；長文脈精度 32K `75.0%`、64K `100.0%`、128K `75.0%`、252K `66.7%` |
| 4. 起動速度（`v1.11.0`） | Warm Engine Init `3,191.1 ms`、Warm API Ready `3.82 s`（初回 tok 込 `3.95 s`）、Cold API Ready 参考値 `10.97 s`（初回 tok 込 `11.24 s`） |
| 5. メモリ常駐 | 常駐エキスパート枠 `10,240` 枠（全常駐）、空き VRAM 64K `7,574〜7,575 MiB` / 128K `6,701 MiB` / 252K `4,947 MiB`、起動後空き RAM `47.13〜48.18 GiB`、ピーク Private `33.94 GiB` |
| 6. Cold Prefill TTFT | 短文 `0.22 s`、32K `11.59 s`、64K `15.22 s`、128K `28.48 s`、252K `62.12 s` |
| 7. 単発 Decode 速度 | 短文 `141.34 tok/s`、32K `144.22 tok/s`、64K `148.00 tok/s`、128K `103.80 tok/s`、252K `106.79 tok/s` |
| 8. MTP 受理率・加速倍率 | 24 回交互実測：受理率 `58.50%`、加速倍率 `1.50×`（`93.53 -> 140.57 tok/s`, `+50.29%`） |
| 9. 並列・熱スループット | 64K 4 並列 `209.20 tok/s`（`H` 比 `7.07×`）、128K 3 並列 `211.22 tok/s`（`H` 比 `2.63×`）；24 問 Wall-Clock `low 174.9 s` / `high 327.1 s`（`H` 比 `-48.5% / -45.9%`） |
| 10. 長文出力・安定性 | 6,000 tok `temp=0`：`word4=0.9633`、無限ループ `0`、`176.50 tok/s`（LG v2 6,400 tok `word4=0.9916`, `line4=1.0000`, 非 JIS `0`）；連続負荷クラッシュ `0` / 5xx `0` / Graph 警告 `0` |
| 11. 日本語純度・推論 | 日本語 300 問（v1 ガード）実質混入 `5/300`（LG v2 高温思考 300 問は実質 `0/300`、120 問 `10.0%`、Cat A/D `0/30`）、外国語 27 問 `23/27`；推論 24 問 `low 50.00% (12/24)` / `high 41.67% (10/24)` |
| 12. エージェント契約・Rank-2 影響 | Smoke `5/5`、実画像 Vision `6/6`、厳格 JSON `6/6 (100%)`、Tool Calling `7/8 (87.5%)`（標準 6 問 `6/6`）；Rank-2 交互速度影響 `-0.41%`〜`+2.92%`、Graph 再キャプチャ `0 回` |

### 5.2 MTP ジャンル別高速化 ＆ 10/12 GB 省 VRAM スケーリング

**内蔵 `blk.40 Q5_K` MTP 高速化（B70 32 GB, 64K, 4 起動交差測定）**

| ジャンル | MTP OFF | MTP ON（`--spec 5 --mtp auto`） | 高速化率 | 受理率 |
|---|---:|---:|---:|---:|
| 全体平均（24 回） | `93.53 tok/s` | `140.57 tok/s` | `+50.29%` | `58.50%` |
| コード | `93.04 tok/s` | `166.09 tok/s` | `+78.52%` | `74.33%` |
| 長文（8K） | `98.46 tok/s` | `181.82 tok/s` | `+84.65%` | `74.31%` |
| 英語 | `92.63 tok/s` | `127.47 tok/s` | `+37.61%` | `52.62%` |
| 日本語 | `92.10 tok/s` | `110.62 tok/s` | `+20.11%` | `46.23%` |

MTP による VRAM 増分は `+682 MiB` にとどまり（B70 で空き `7,737 MiB`・全 `10,240` 枠常駐）、MTP OFF 時は 0-ULP 完全一致を維持します。

**省 VRAM スケーリング（32 GB RAM バルーン模擬 + `--vram-budget-mib`, 64K）**

| 模擬 GPU | モード | 実消費 VRAM | エキスパート枠 | Decode 床 | 状態 |
|---|---|---:|---:|---:|---|
| 10 GB（Arc B570 模擬） | MTP OFF | `9.25 GiB` | `2,652` | `92.31 tok/s` | PASS（Smoke `5/5`, OOM 0） |
| 10 GB（Arc B570 模擬） | MTP ON（`--batch auto` -> 1 枠） | `8.46 GiB` | `2,457` | `100.51 tok/s` | PASS（Smoke `5/5`, OOM 0） |
| 12 GB（Arc B580 模擬） | MTP OFF | `11.25 GiB` | `4,677` | `90.35〜92.24 tok/s` | PASS（Smoke `5/5`, OOM 0） |
| 5 GB（極限下限テスト） | 自動 MTP OFF フォールバック | `4.05 GiB` | `451` | 安全縮退 | PASS（OOM 0） |

**長文脈収容と冷間 JIT 並列耐性（B70 32 GB）**

- **128K コンテキスト**: 全 `10,240` 枠常駐、`--batch auto` で 3 並列同時収容（空き VRAM `1,161 MiB`、合計 `211.22 tok/s`）。
- **252K コンテキスト**: 全 `10,240` 枠常駐（単スロット空き VRAM `4,947 MiB`）、`--batch auto` は自動で 1 枠へ安全縮退（OOM 0）。
- **冷間 JIT（`SYCL_CACHE_PERSISTENT=0`）+ MTP ON + 4 並列**: 起動時 MTP JIT 事前ウォームアップおよびスロット別非 MTP 安全縮退により 8/8 HTTP 200・クラッシュ 0 件を検証済み。
- **Direct-I/O ダブルバッファ `blk.40` MTP 高速ロード ＆ `dgpu_all_resident` 適応窓既定化（`v1.16.0` → `v1.17.1`）**: 非バッファ・ダブルバッファ読込により `blk.40` MTP ロード時間を **`0.42 s -> 0.16〜0.20 s`**（NVMe 実測 `2,848〜3,699 MiB/s`）へ短縮。さらに `v1.17.1` では全 `10,240/10,240` 枠常駐（`hit=100.0%`）の B70 において **`dgpu_all_resident`** 適応窓を `Auto` 既定有効化し、4 プロンプト × 192 tok（`--spec 4 --mtp auto --max-context 65536 --kv int8`）で加重 **`139.62 → 142.05 tok/s`（`+1.74%` vs `v1.17.0`、`ja_tech 103.29` / `py_algo 156.21` / `cpp_design 164.59` / `json_spec 166.64 tok/s`）** を達成しています。

## 6. `ArcHitecture-F-loop`（`Qwen4-35B-A3B` Adaptive Looped 深思考）

### 6.1 共通 12 項目スコアカード

| 項目 | 実測値・仕様 |
|---|---|
| 1. モデル・バイナリ | `Qwen4-35B-A3B UD-Q4_K_XL` + `engram-Q8_0` + `loop_sidecar.safetensors`（`--loop-mode auto --loop-passes 3`） / `architec-q4.exe` (`31,086,080 B` / `29.65 MiB`) |
| 2. 機材・電力枠 | Desktop 64 GB / 32 GB RAM + Intel Arc Pro B70 32 GB |
| 3. コンテキスト・KV | 既定 64K（最大 252K）、KV `int8`（`commit_p1` 1×KV キャッシュにより 32K->128K 追加 KV 増分 `0 MiB`）；長文脈精度 32K/64K/128K `75.0%`、252K `66.7%` |
| 4. 起動速度（`v1.11.0`） | Warm Engine Init `3,263.7 ms`、Warm API Ready `3.83 s`（初回 tok 込 `4.06 s`）、Cold API Ready 参考値 `11.22 s`（初回 tok 込 `11.48 s`） |
| 5. メモリ常駐 | 常駐エキスパート枠 `10,240` 枠（全常駐）、空き VRAM 64K `7,574 MiB` / 128K `6,698 MiB` / 252K `4,944 MiB`、起動後空き RAM `47.08〜48.14 GiB`、ピーク Private `34.05 GiB` |
| 6. Cold Prefill TTFT | 短文 `0.29 s`、32K `11.67 s`、64K `15.16 s`、128K `28.50 s`、252K `61.37 s` |
| 7. 単発 Decode 速度 | 短文 `102.56 tok/s`、32K `106.35 tok/s`、64K `78.47 tok/s`、128K `71.21 tok/s`、252K `78.34 tok/s` |
| 8. MTP 受理率・加速倍率 | 受理率 `69.50%`（`278/400`, `v1.11.0` 実測、MTP ON `102.81 tok/s`）；加速倍率：参考（同系 F 実測: `1.50×`） |
| 9. 並列・熱スループット | 64K 4 並列 `138.09 tok/s`（`H` 比 `4.67×`）、128K 3 並列 `139.98 tok/s`（`H` 比 `1.74×`）；24 問 Wall-Clock `low 274.9 s` / `high 492.2 s`（`H` 比 `-19.1% / -18.7%`） |
| 10. 長文出力・安定性 | 6,000 tok `temp=0`：`word4=0.9548`、無限ループ `0`、`112.68 tok/s`；連続負荷クラッシュ `0` / 5xx `0` / Graph 警告 `0` |
| 11. 日本語純度・推論 | 日本語 300 問実質混入 `8/300`（LG v2 120 問：参考（同系 F 実測: `10.0%`））、外国語 27 問 `23/27`；推論 24 問 `low 45.83% (11/24)` / `high 50.00% (12/24)`（完答正答率 `92.3%`） |
| 12. エージェント契約・Rank-2 影響 | Smoke `5/5`、実画像 Vision `6/6`、厳格 JSON `6/6 (100%)`、Tool Calling `7/8 (87.5%)`；Rank-2 実行時 Graph 再キャプチャ `0 回`（カーネル速度影響の正本は 8.1 節参照） |

### 6.2 `Auto` Gear パス分布・難問 `high` 推論改善・Adaptive Looped カーネル効率

**固定 24 問 推論・コード・数学比較（`H` vs `F` vs `F-loop`）**

| モデル | 水準 | 総合正答率 | アルゴリズム (6) | バグ修正/C++ (6) | 論理推論 (6) | 競技数学 (6) | 完答問題正答率 |
|---|---|---:|---:|---:|---:|---:|---:|
| `H` | `low` | `14/24 (58.33%)` | `5/6` | `3/6` | `4/6` | `2/6` | `14/24 (58.3%)` |
| `H` | `high` | `11/24 (45.83%)` | `4/6` | `2/6` | `4/6` | `1/6` | `11/12 (91.7%)` |
| `F` | `low` | `12/24 (50.00%)` | `5/6` | `2/6` | `4/6` | `1/6` | `12/16 (75.0%)` |
| `F` | `high` | `10/24 (41.67%)` | `4/6` | `1/6` | `4/6` | `1/6` | `10/15 (66.7%)` |
| `F-loop` | `low` | `11/24 (45.83%)` | `4/6` | `2/6` | `4/6` | `1/6` | `11/14 (78.6%)` |
| `F-loop` | `high` | `12/24 (50.00%)` | `5/6` | `1/6` | `4/6` | `2/6` | `12/13 (92.3%)` |

- **`Auto` Gear 動的パス配分**: 難問 `high` 推論では `mean_passes = 2.03`（`p1 = 35.5%` / `p2 = 26.4%` / `p3 = 38.1%`）へ自律適応し、`F` 比で総合 **`+8.33 pt`**・完答問題正答率 **`+25.6 pt`** を上回りました。通常応答では `p1 = 50.4%`・平均 `1.74` パスへ抑制して速度と品質を両立します。
- **Adaptive Looped カーネル効率（4 起動交差測定, B70 32 GB）**: ベクトル化 `uint32` BF16 コアレス `lowrank_delta` と単一パス融合 `rms_blend` により、`Auto` Gear 単発 **`+4.81%`**（`102.22 tok/s`、床 `+3.46%`）、`Fixed T=3` 単発 **`+3.81%`**、`Batch4` R2 **`+3.43%`**（`138.59 tok/s`）の高速化を達成しています。`T=1` パリティは 0-ULP 完全一致、32K->128K `commit_p1` による追加 KV 増分は **`0 MiB`** です。

## 7. `ArcHitecture-S`（Core Ultra 7 258V / 32 GB UMA / Arc 140V 16 GB）

### 7.1 共通 12 項目スコアカード

| 項目 | 実測値・仕様 |
|---|---|
| 1. モデル・バイナリ | `Qwen4-35B-A3B UD-IQ4_XS` + 同梱 `engram-IQ4_NL`（ゼロフラグ 3 層 UMA ゼロコピー） / `architec-q4.exe` (`31,086,080 B` / `29.65 MiB`) |
| 2. 機材・電力枠 | Intel Core Ultra 7 258V（8C/8T）、31.52 GiB LPDDR5X-8533 UMA、Intel Arc 140V 16 GB；PL1 17W 定常 / PL2 バースト |
| 3. コンテキスト・KV | 既定 32K（64K プリセット対応）、KV `int8`；32K 枠 `6,509〜7,752` 枠 / 64K 枠 `7,389` 枠 |
| 4. 起動速度（`v1.11.0`） | Warm Engine Init `6,850.8 ms`、Warm API Ready `7.68 s`（初回 tok 込 `8.56 s`）、Cold API Ready 参考値 `10.61 s`（初回 tok 込 `11.52 s`） |
| 5. メモリ常駐 | UMA 共有メモリ（専用 VRAM 報告 `0`）、起動後空き RAM `4.20〜4.25 GiB`、6,400 tok 耐久最小空き RAM `3.10〜3.69 GiB`、推論中 WS 膨張 `0.00〜0.01 GiB` |
| 6. Cold Prefill TTFT（`v1.11.0`） | 1K `6.32 s`（`161.3 tok/s`）、4K `15.83 s`（`257.5 tok/s`）、8K `28.22 s`（`289.5 tok/s`）、16K `58.78 s`（`278.6 tok/s`） |
| 7. 単発 Decode 速度 | クリーン UMA 確定値：PL1 17W 定常 wall `21.55 tok/s` / 純 decode `24.33 tok/s`（非同期 L1 Hot-Swap 有効）、PL2 バースト純 decode `28.2〜31.6 tok/s`（ピーク `31.2 tok/s`） |
| 8. MTP 受理率・加速倍率（`v1.11.0`） | 受理率 `72.44%`（`276/381`）、相対加速率 `1.27×`（decode `1.268×` / wall `1.224×`） |
| 9. 並列・熱スループット | PL1 17W 定常 5 連連続 `18.93 -> 20.35 tok/s`（熱ダレ `0%`）；非同期 Hot-Swap 統合 5 連 `22.53 -> 29.60 tok/s`、長文第 1 章 `30.27 tok/s` |
| 10. 長文出力・安定性 | 6,400 tok 連続耐久：`word4=0.9895〜1.0000`、`line4=1.0000`、`win32=0.9984〜1.0000`、非 200 応答 `0`、非 JIS/ハングル/置換文字 `0/0/0` |
| 11. 日本語純度・推論 | LG v2 外国語 `23/27`、Rank-2 12 問汚染 `0/12 (0.0%)`、`distinct-2 = 0.7505`；推論 24 問：参考（同系 F 実測: `low 50.00%` / `high 41.67%`） |
| 12. エージェント契約・Rank-2 影響 | `jinja2` 有効時（`v1.11.0` 実測）：Smoke `5/5`（Tool Calling `2/2`・厳格 JSON `2/2`・SSE・Health・Metrics）、標準 Tool Calling `6/6 (100%)`、実画像 Vision PASS；Rank-2 交互 PL1 `-0.24%`、Graph 再キャプチャ `0 回` |

### 7.2 PL2 / PL1 17W 連続安定・非同期 L1 Hot-Swap・32K `draft_vocab`・64K UMA / `--ephemeral`

**PL2 バースト vs PL1 17W 定常 ＆ UMA 最適化比較**

| 動作領域 / モード | 起動時間 | 空き物理 RAM（`avail_phys`） | 推論中 WS 膨張 | 実測速度 | 備考 |
|---|---:|---:|---:|---|---|
| PL2 バースト（冷間起動） | `7.4〜10.2 s` | `3.78〜3.87 GiB` | `0.00 GiB` | ピーク `31.2 tok/s`（純 decode / wall `30.64 tok/s`） | 3 層 UMA（L1 `usm_host` + L2 非 WDDM `2 GiB`） |
| PL2 5 連連続（E2E 初回） | `8.67 s` | `3.08〜3.12 GiB` | `0.00 GiB` | 純 decode `28.2〜31.6 tok/s`（wall `26.07〜28.71`） | 実効 L1 ヒット率 `99.3%`、`draft_vocab 32K` + Vision 常駐 |
| PL1 17W 定常（非同期 L1 Hot-Swap 有効） | `8.17 s` | `3.33〜3.73 GiB` | `0.00 GiB` | wall `21.55 tok/s` / 純 decode `24.33 tok/s`（旧版比 `+8.34%` wall / `+6.64%` decode） | 冷間初回 decode `+10.72%`（`20.83 -> 23.07 tok/s`）、Python コード `+15.35%` |
| MTP OFF 対照（UMA ON vs `ARCHI_UMA_DISABLE=1`） | `8.64 s` vs `10.75 s` | `4.06〜4.17 GiB` vs `4.21 -> 1.32 GiB` | `0.00 GiB` | `16.43` vs `12.48 tok/s`（`+31.7%`） | MTP 無効時でも 3 層 Direct I/O + L2 の高速化・省メモリを実証 |
| 64K コンテキスト + `--ephemeral` 機密モード | `8.14 s` | `4.16〜4.53 GiB` | `0.00 GiB` | 24,747 tok 入力 decode `25.35 tok/s`（針検索完全一致） | ディスク書込 `0 B`・一時フォルダ増 `0`・`/v1/conversations` 無効化検証済 |
| `UD-Q4_K_XL`（19.9 GiB, 16K） | `9.20 s` | `3.68〜3.78 GiB` | `0.00 GiB` | `16.21〜19.41 tok/s`（PL1 定常） | 32 GB UMA 上でメモリ枯渇ゼロ完走 |

**頻度校正 `draft_vocab`（258V PL1 17W 定常 交差測定）**

| 語彙サブセット | ドラフト Head 容量 | Python コード (wall) | 日本語解説 (wall / 受理率) | C++ アルゴリズム (wall) | 平均 (wall) |
|---|---:|---:|---:|---:|---:|
| フル `248,320` | `397.9 MiB`（`1.00×`） | `21.17 tok/s` | `17.24 tok/s`（`61.5%`） | `18.07 tok/s` | `18.83 tok/s` |
| `32,768`（UMA 推奨既定） | `52.5 MiB`（`7.58×`） | `22.26 tok/s`（`+5.1%`） | `18.61 tok/s`（`+7.9%`, `64.6%`） | `18.94 tok/s`（`+4.8%`） | `19.94 tok/s`（`+5.9%`） |
| `16,384` | `26.2 MiB`（`15.16×`） | `19.22 tok/s` | `22.22 tok/s`（`+28.9%`, `73.7%`） | `18.01 tok/s` | `19.82 tok/s`（`+5.3%`） |

Desktop Arc Pro B70 側では dGPU 判定により UMA パスは自動非活性（`0`）となり、MTP OFF 時の 3/3 0-ULP 完全一致と非退行が確認されています。

### 7.3 `v1.17.1` 動的 DXGI 24 GB 全常駐 `exec_res_` ＆ 4 層 UMA RAM 安全ガード実測（258V 32 GB UMA）

`v1.17.1` では `dxgi.dll` 動的ロード（`static_dxgi=False`）による共有 GPU 上限自動検出・自動 `ARCHI_HC_Q8`（`+0.62 GiB` 還元）・全常駐単一グラフ `exec_res_` および 4 層 UMA RAM 安全ガードを実装し、手動環境変数ゼロで以下を実測検証しています：

| 検証条件（258V 32 GB UMA, `Qwen4-35B-A3B UD-IQ4_XS`） | 常駐スロット / `exec_res_` | プロファイル / ガード動作 | 推論中最小 `avail_phys` | 平均 `tok/s` | フリーズ / OOM |
|---|---|---|---:|---:|---|
| `v1.17.0` 既定（比較基準） | `2,781` 枠 / なし | 旧部分常駐 | — | `8.17` | — |
| **Q-UMA1 24 GB 全常駐（`auto`, 手動 env ゼロ）** | **`10,240/10,240`** / **`exec_res_[4,2,1,3]`** | **`uma_all_resident`**, `L2=0`, `hotswap=off` | `2.042 GiB`（終了時） | **`22.50`**（`+14.97%` vs `off 19.57`） | **0 件** |
| **4 層安全ガード連続実行 `safe_zero_env_24gb_auto`**（アプリ稼働中 `avail=21.69 GiB`） | `7,025` 枠（`wddm=17,163 MiB`, `graph_res=3,072 MiB`） | Layer 1/2 安全部分縮退＋`ARCHI_HC_Q8` 自動 (`+0.62 GiB`) | **`3.502 GiB`**（回復 1.0 s → `21.82 GiB`） | **`17.47`**（`+114%` vs `v1.17.0`） | **0 件** |
| **4 層安全ガード連続実行 `safe_zero_env_24gb_off`**（`--mtp-adaptive-window off`） | `7,413` 枠（`graph_res=3,072 MiB`） | Layer 1/2 安全部分縮退＋`ARCHI_HC_Q8` 自動 | **`3.110 GiB`**（回復 1.0 s → `21.67 GiB`） | **`18.48`**（`+126%` vs `v1.17.0`） | **0 件** |
| **4 層安全ガード連続実行 `safe_cap_18gb_auto`**（18 GB 既定枠模擬 `17,408 MiB`） | `7,316` 枠（`graph_res=3,072 MiB`） | 18 GB 既定枠安全動作＋`ARCHI_HC_Q8` 自動 | **`3.112 GiB`**（回復 1.0 s → `21.68 GiB`） | **`17.81`**（`+118%` vs `v1.17.0`） | **0 件** |

## 7.5 `ArcHitecture-M5`（`Mistral 5 Nano Preview` 95B-A7B `MXFP4`・テキスト専用 / Phase M5-XT）

**Desktop Intel Arc Pro B70 32 GB ＋ AMD Ryzen 9 9950X3D ＋ 64 GB DDR5** における `v1.17.0`（Phase M5-XT, `architec-m5-1.17.0`）検証済み実測値（`--max-context 32768 --trunk-precision fp8 --vram-min-free-mib 1250 --prefill-chunk 512 --m5-gear-policy dynamic --eviction-guard --max-think-frac 0.75`、ゼロ重みスクラッチ FP8 XMX Prefill `w_bf16=0 B`、受理限定 `dynamic_l1`、`1-SG WG=16 RPerSg=2` Verify GEMV、B70 実測校正 4-Gear 非対称ヒステリシス、`EvictionGuard` 統合）：

| 項目 | 実測値（Phase M5-XT / `architec-m5-1.17.0`） |
|---|---|
| モデル・バイナリ | `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`（`55.78 GiB`）＋ `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` / `architec-m5.exe`（`architec-m5-1.17.0`, `2,806,784 B`, `MIT`, SPIR-V `6` イメージ, `1,270,156 B`, `174` エントリ, `CO=0, NC=0`, `ocloc` スピル `bmg/lnl 0 B`） |
| Warm パック起動時間（`--pack-cache`） | **`14.9〜16.4 s`**（初回 `m5_v3_fastload.pack` 生成時は約 `150 s`） |
| 稼働時空き物理 RAM / 空き VRAM | RAM **`35.5〜48.6 GiB`**（実使用 `13〜26 GiB`） \| VRAM **`1,363 MiB`**（`v1.16.4` `1,332 MiB` 比 **`+31 MiB`**、`L1=8,038` スロット、`xmx_w_bf16_bytes=0 B`） |
| Zero-Scratch FP8 XMX Prefill | `T=512`: **`661.54 tok/s`**（`+5.49%`） \| `T=1024`: **`647.77 tok/s`**（`+4.21%`） \| `T=4096`: **`572.78 tok/s`**（`+3.99%`） \| 数値整合 **`kl16 = 0.000000`**（Top-1 100% 一致） |
| Decode 速度（4-Gear `dynamic`, 8 条件全勝） | `ja_prose` **`82.32 tok/s`**（`+27.77%` vs `legacy`, `2.72×` vs `OFF`） \| Creative `T=0.85` CVec v4 ON **`74.12 tok/s`**（`+26.21%`, `2.11×`） \| `tool_json`（CVec ON） **`66.08 tok/s`**（`+13.84%`） \| `long_qa`（CVec ON） **`66.04 tok/s`** \| `py_code` **`65.07 tok/s`** \| **8 条件平均 `66.00 tok/s`（`+11.80%` vs `legacy 59.04`, `1.96×` vs `OFF 33.72`）** |
| Greedy 無劣化パリティ | Dynamic `44/44` ＋ Legacy `8/8` ＝ 計 **`52/52`（`100.0%`）0-mismatch** |
| 即答 TTFT / 安全機構 | `reasoning_effort="none"` **`0.26 s`** \| `EvictionGuard` Stage-1 WS トリム＋5 s デッドマン（`0xE000004D`）＋`QUIT` `1.36 s` クリーン終了実証 |
| エージェント・品質・Control Vector | Tool Calling **`8/8`** \| 厳格 JSON **`6/6`** \| CWE セキュリティ **`4/4`** \| 非 CP932 混入 **`0`** \| テキスト専用（`images: false`） \| `3072d` × 3 ストリーム Rank-1..6 Control Vector v4（Harmless KL `0.0711` / max `0.1268`） |

**Phase M5-XT（`M5-XT Legacy` vs `M5-XT Dynamic` 4-Gear ヒステリシス, B70 同一ロード実測）**

| 条件（`dmtp_look`, hybrid） | `OFF` | `M5-XT Legacy` | **`M5-XT Dynamic`** | `Dyn` vs `Legacy` | `Dyn / OFF` | `Dynamic` ギア分布 `[G0,G1,G2,G3]` |
|---|---:|---:|---:|---:|---:|---|
| `cvec_off / ja_prose` | `30.26` | `64.42` | **`82.32 tok/s`** | **`+27.77%`** | `2.72×` | `[1, 14, 11, 18]` |
| `cvec_off / long_qa` | `36.23` | `61.18` | **`62.60 tok/s`** | **`+2.33%`** | `1.73×` | `[0, 14, 26, 14]` |
| `cvec_off / py_code` | `31.71` | `61.02` | **`65.07 tok/s`** | **`+6.65%`** | `2.05×` | `[1, 4, 21, 26]` |
| `cvec_off / tool_json` | `32.76` | `57.02` | **`62.39 tok/s`** | **`+9.42%`** | `1.90×` | `[0, 17, 29, 12]` |
| `cvec_on / ja_prose` | `35.22` | `54.57` | **`64.58 tok/s`** | **`+18.33%`** | `1.83×` | `[1, 29, 18, 11]` |
| `cvec_on / long_qa` | `34.98` | `61.62` | **`66.04 tok/s`** | **`+7.18%`** | `1.89×` | `[0, 5, 21, 20]` |
| `cvec_on / py_code` | `34.57` | `54.42` | **`58.95 tok/s`** | **`+8.33%`** | `1.71×` | `[0, 7, 29, 21]` |
| `cvec_on / tool_json` | `34.01` | `58.04` | **`66.08 tok/s`** | **`+13.84%`** | `1.94×` | `[1, 11, 28, 13]` |
| **8 条件平均** | **`33.72`** | **`59.04`** | **`66.00 tok/s`** | **`+11.80%`** | **`1.96×`** | **8/8 全勝（回帰 0）** |
| **`Creative T=0.85` (CVec v4 ON)** | `35.08` | `58.73` | **`74.12 tok/s`** | **`+26.21%`** | **`2.11×`** | `[1, 12, 21, 14]` |
| `len256 / ja_prose` | `33.65` | `59.19` | **`64.08 tok/s`** | **`+8.26%`** | `1.90×` | `[7, 59, 34, 22]` |
| `len256 / py_code` | `34.40` | `50.45` | **`60.28 tok/s`** | **`+19.50%`** | `1.75×` | `[5, 24, 50, 37]` |

## 7.6 `ArcHitecture-MG`（`Meta Muse Glimmer 1.5` 30B Dense ＋ BF16 `ViT-G/14` Vision ＋ `DFlash-2` / Phase MG-5.1〜MG-6.1）

**Desktop Intel Arc Pro B70 32 GB** および **Laptop Core Ultra 7 258V（32 GB UMA）** における `v1.16.4`（Phase MG-6 & MG-6.1, `architec-mg-1.16.4`）検証済み実測値（純 MIT GSQ-RCO 全 15 量子化型・SLM コードブック＆ゼロバンク衝突 `KC=128 GRF-128` XMX・DFlash `Q6_K` XMX 化・258V UMA 部分 `MapViewOfFile` ＆ オンデマンド Vision・`EvictionGuard`）：

| 項目 | 実測値（`architec-mg-1.16.4`） |
|---|---|
| モデル・バイナリ | B70 主力：`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`（`14.61 GiB`, 52 層＝39 Local SWA `W=2048`＋13 Global NoPE, `6656d`, GQA `16:1`, INT4 QAD 厳密一致率 `99.90%`）＋ `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`（`3.59 GiB`, 50 層 ViT-G/14）＋ `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`（`1.53 GiB`, 5 層非因果 Block-Diffusion）<br/>258V UMA / 省 VRAM：`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`（`11.76 GiB`）＋ `mmproj-Q8_0` / `BF16` ＋ `dflash-Q4_K`<br/>バイナリ：`architec-mg.exe`（`architec-mg-1.16.4`, `4,371,456 B`, `MIT`, SPIR-V `7/10` イメージ, `2.41〜2.81 MB`, `CO=0, NC=0`, `ocloc` スピル `bmg/lnl 489/489 = 0 B`） |
| フル共存 API Ready / 空き VRAM（B70） | Ready **`10.09〜11.8 s`** \| 空き VRAM：`UD-Q4_K_XL` **`11,303 MiB`**（`11.04 GiB`、`d_bf16_scratch_=0 B`） / `GSQ-RCO-IQ3_XXS` **`21,902 MiB`**（`21.39 GiB`） |
| B70 `UD-Q4_K_XL` 性能（`C=1024`, 4-Gear） | 4K / 32K Prefill：**`1,175.35` / `893.79 tok/s`** \| W2 Algo Code（`auto`）：**`169.03 tok/s`**（`k15` **`176.01`**, `5.59×` vs `M=1`） \| W1 Tool JSON：**`97.11 tok/s`**（`k15` `98.28`） \| W3 Coding：**`71.56 tok/s`** \| W4 日本語 `T=1.0`：**`34.63 tok/s`**（`v1.16.4` でも `99.8%〜100.5%` ＆ 0-ULP 非退行確認済） |
| B70 `GSQ-RCO-IQ3_XXS` 性能（Phase MG-6.1） | 4K / 32K Prefill：**`464.15` / `412.45 tok/s`** \| Verify `M=8 / M=16`：**`117.15 / 118.38 ms`**（`-43.8% / -51.3%`） \| Draft `K=7 / K=15`：**`12.70 / 13.74 ms`**（`-41.1% / -60.8%`） \| W2 Algo Code：**`79.21 tok/s`**（**`+108.4%`**, 2.08×） \| W1 Tool JSON：**`44.67 tok/s`**（**`+100.5%`**, 2.00×） \| W3 Coding：**`23.48 tok/s`**（`+75.5%`） \| W4 日本語 `T=1.0`：**`15.83 tok/s`**（`+22.0%`, `g3=0`） \| Greedy 全 7 通り 100% 一致 |
| **258V 32 GB UMA `GSQ-RCO-IQ3_XXS` 性能** | プロセス WorkingSet **`11.791 GiB`**（二重常駐解消 **`-9.2 GiB`**, `token_embd` 部分マップ `2.50 GiB`, DFlash マップ `0 B`） \| 4K Prefill（`chunk=512`）：**`51.80 tok/s`**（**`+142.1%`**, 2.42×） \| PL1 17W 定常 W2 Algo Code：**`17.83 tok/s`**（**`+83.1%`**） \| W1 Tool JSON：**`9.57 tok/s`**（`+37.5%`） \| W3 Coding：**`5.48 tok/s`**（`+36.0%`） \| W4 日本語 `T=1.0`：PL2 **`4.52`** / PL1 **`4.07 tok/s`**（`g3=0`） \| オンデマンド Vision 実画像 E2E：**PASS（解放後 VRAM `0 B`）** |
| 内蔵 `ViT-G/14` Vision ＆ `6656d` CVec | B70 実画像 Vision **`6/6 PASS`**（一時 `vis-*` `0 件`） \| `6656d` Dual-Mode Zero-Regraph CVec：4 プロファイル動的切替時の Graph 再録画 **`0 回`**（`strict_guard` KLD `0.000988`, `creative` 境界非拒否 `40%→100%`・Tool JSON `8/8`） |

**`GSQ-RCO-IQ3_XXS` Phase MG-6 → MG-6.1 改善比較（Desktop B70 ＆ Laptop 258V 32 GB UMA）**

| ワークロード（`auto`） | B70 MG-6 | **B70 MG-6.1 (`v1.16.4`)** | B70 改善 | 258V PL1 MG-6 | **258V PL1 MG-6.1 (`v1.16.4`)** | 258V 改善 |
|---|---:|---:|---:|---:|---:|---:|
| W2 Pure Algorithm Code | `38.01` | **`79.21 tok/s`** | **`+108.4%`** | `9.74` | **`17.83 tok/s`** | **`+83.1%`** |
| W1 Tool Calling JSON | `22.28` | **`44.67 tok/s`** | **`+100.5%`** | `6.96` | **`9.57 tok/s`** | **`+37.5%`** |
| W3 Coding Python | `13.38` | **`23.48 tok/s`** | **`+75.5%`** | `4.03` | **`5.48 tok/s`** | **`+36.0%`** |
| W4 日本語自由対話（`T=1.0`, `g3=0`） | `12.98` | **`15.83 tok/s`** | **`+22.0%`** | `3.29` | **`4.07 tok/s`**（PL2 `4.52`） | **`+23.7%`**（PL2 `+38.7%`） |
| 4K Prefill | `429.10` | **`464.15 tok/s`** | `+8.2%` | `21.40` | **`51.80 tok/s`** | **`+142.1%`** |

## 7.7 `ArcHitecture-X`（`DeepSeek-V4.1-Flash-1214` 748B `UD-IQ1_S + MXFP8` Dual-NVMe / Phase XT-9）

**Desktop Intel Arc Pro B70 32 GB ＋ AMD Ryzen 9 9950X3D ＋ 64 GB DDR5 ＋ 別物理 Dual-NVMe** における `v1.16.3`（Phase XT-9, `architec-ds4-1.16.3`）および `v1.17.1`（OpenAI `role: "developer"` 対応＋Launcher 引数浄化）検証済み実測値：

| 項目 | 実測値（Phase XT-9 / `architec-ds4-1.16.3`） |
|---|---|
| モデル・バイナリ | `DeepSeek-V4.1-Flash-1214`（748B `UD-IQ1_S` P320 + `MXFP8` + Engram + Compact DSpark） / `architec-ds4.exe`（`architec-ds4-1.16.3`, `6,694,400 B`, `MIT`, SPIR-V `9` イメージ, `3,649,228 B`, `423` エントリ, `CO=0, NC=0`）＋ 純 CPU `architec-ds4-vision.exe`（VRAM `0 B`） |
| Zero-Scratch XMX Prefill（XT-9A） | `Ds4XmxScratch` **`176.00 → 4.00 MiB`（`-172.00 MiB` 削減）** \| L1 常駐エキスパート枠 **`2,607〜2,629` スロット**（`+22` 増枠、空き VRAM `1,246〜1,469.5 MiB`） \| Prefill `T=256 / 512 / 1024`：**`29.54 / 65.25 / 116.34 tok/s`**（Slot 1: `117.16 tok/s`） |
| ゼロ誤差 FP32 `1-SG WG=16` Verify（XT-9B） | Trunk 大 N 射影へ `fp32_sg16=1` ＋ LM Head `dense_opt` を既定採択：Greedy **`320/320`（`100.0%`）完全一致**、`eval_ja_en` **`+2.92%〜+4.22%`**（Verify `-7.94〜-11.26 ms/r`） |
| 4-Gear 非対称ヒステリシス（XT-9C） | 固定 L1 厳密比較（3 カテゴリ × 160 tok = **480 tok**）：**`480/480`（`100.0%`）出力完全一致**、`eval_json` **`19.06 tok/s`（`+3.70%`）**・`eval_ja_en` **`9.28 tok/s`（`+5.57%`）**・`eval_cpp` **`18.73 tok/s`**（3 カテゴリ平均 **`15.69 tok/s` [`+2.42%`]**） \| 動的 L1 併用時：`eval_json` **`20.67`** / `eval_cpp` **`19.47`** / `eval_ja_en` **`11.52 tok/s`** |
| `5120d` `mHC` ControlVector ＆ エージェント契約 | Win32 GUI ワンクリック 5120d 自己校正 E2E（64 ペア/40 アンカー、`word4=1.000`, `project:8-33:r2`）＋ `--serve` 推論 PASS \| OpenAI **`role: "developer"`** HTTP 200（SSE・日本語応答）・並列 Tool Calling・厳格 `json_schema`・実画像 Vision・`EvictionGuard` 全 PASS |

**Phase XT-9C 固定 L1 厳密出力不変性 ＆ 4-Gear 比較（`dyn_l1=0`, 480 tok, B70 実測）**

| カテゴリ | `legacy` (`tok/s`, `ver ms/r`) | **`dynamic` (`tok/s`, `ver ms/r`, `gears [g0,g1,g2,g3]`)** | 速度比 | 出力不変性 |
|---|---|---|---|---|
| `eval_cpp`（C++ アルゴリズム） | `18.80` (`252.83 ms`) | **`18.73 tok/s`** (`253.96 ms`, `[0, 0, 24, 8]`) | `-0.37%` | **`160/160` (100.0%)** |
| `eval_json`（構造化 JSON） | `18.38` (`259.02 ms`) | **`19.06 tok/s`** (`241.67 ms`, `[0, 3, 24, 6]`) | **`+3.70%`** | **`160/160` (100.0%)** |
| `eval_ja_en`（日英難問推論） | `8.79` (`255.05 ms`) | **`9.28 tok/s`** (`224.39 ms`, `[0, 47, 26, 0]`) | **`+5.57%`** | **`160/160` (100.0%)** |
| **3 カテゴリ平均 / 合計** | `15.32 tok/s` | **`15.69 tok/s`** | **`+2.42%`** | **`480/480` (100.0%)** |

## 8. ランタイム制御・マルチモーダル共通性能

### 8.1 Dual-Mode Rank-2 Control Vector 速度影響 ＆ 自己校正 GGUF 生成所要時間

**カーネル速度影響（暖機バイアス除去済み交互 2×交差測定・正本）**

| 対象・条件 | OFF 速度 | Rank-2 ON 速度 | 速度差 | MTP 受理率差 | `SYCL Command Graph` 再キャプチャ |
|---|---:|---:|---:|---:|---:|
| Desktop B70 `F`（`over_refusal`, `1.25 / 1.0625`） | `138.56 tok/s` | `138.00 tok/s` | `-0.41%` | `+2.49 pp`（`59.14 -> 61.63%`） | `0 回` |
| Desktop B70 `F`（`composite`, `1.25 / 1.0625`） | `138.73 tok/s` | `142.78 tok/s` | `+2.92%` | `+4.79 pp`（`59.16 -> 63.94%`） | `0 回` |
| Laptop 258V `S` PL1 定常（`over_refusal`, `1.00 / 0.85`） | `18.90 tok/s` | `18.86 tok/s` | `-0.24%` | `-0.49 pp`（`70.38 -> 69.89%`） | `0 回` |
| 全 5 プリセット共通（`H` / `L` / `F` / `F-loop` / `S`、動的スケール切替 9 ステップ含む） | — | — | カーネル負荷 1% 未満 | — | 全プリセット `0 回` |

- **自由生成時の実効速度に関する注記**: 融合 SYCL 直交射影カーネル自体のオーバーヘッドは 1% 未満かつ `SYCL Command Graph` 再キャプチャ 0 回ですが、自由生成時の実効 `tok/s` は出力文面の変化に伴う MTP 受理率や `F-loop` パス数の変動により数 % 前後します。
- **`Qwen3.8` / `Qwen4` Control Vector v4 対応（`v1.16.0`）**: `architec.exe` および `architec-q4.exe` 双方で 256 プローブ・`output_hc` readout tap・Rank-1..6 Modified Gram-Schmidt 直交化・`apply_target == 1`（`branch_writes`）・Pass-2 On-Policy steered tap・`F-loop` `loop_pass == 0` 保護（Decode Verify / Prefill 双方整合）に対応（B70 実機 Rank-5 `branch_writes` スモーク、`archi_cvec_test 1,073/1,073`、`archi_q4_cvec_test 24,907/24,907` 合格）。

**自己校正 GGUF 生成所要時間・最小空き物理 RAM 参考表（`tools/calibrate_cvec.py`）**

| 実行条件・機材 | 次元・対象 | `composite` | `over_refusal` | `ja_natural` | 最小空き物理 RAM（実測） |
|---|---|---|---|---|---|
| 初回単独フル実行（40 アンカー計算 + 対照ペア抽出 + 動作スモーク込み） | Desktop B70 `H` (`2560d`) | `867.3 s` | `553.1 s`（再実行 `219.4〜234.3 s`） | — | `0.26〜0.85 GiB`（`over_refusal` 計測） |
| 初回単独フル実行（40 アンカー計算 + 対照ペア抽出 + 動作スモーク込み） | Desktop B70 `F` (`2048d`) | `279.3〜458.1 s` | `242.0 s` | — | `29.64 GiB`（`over_refusal` 計測） |
| 初回単独フル実行（全量 40 アンカー） | Laptop 258V `S` (`2048d`) | `1,056.3 s` | — | — | `3.24 GiB` |
| 2 回目以降（同一モデルのアンカーキャッシュ再利用時・40 アンカー） | Desktop B70 `H` (`2560d`) | — | `64.7 s` | `62.5 s` | — |
| 2 回目以降（同一モデルのアンカーキャッシュ再利用時・40 アンカー） | Desktop B70 `F` (`2048d`) | — | `42.9 s` | `42.0 s` | — |
| 2 回目以降（同一モデルのアンカーキャッシュ再利用時・40 アンカー） | Laptop 258V `S` (`2048d`) | — | `52.6 s` | `51.2 s` | `10.11〜10.13 GiB` |
| Laptop 258V UMA 既定プロファイル（12〜16 ペア + 10 アンカー、スモーク込み） | Laptop 258V `S` (`2048d`) | `159.6 s`（6×2 ペア） | `127.8 s`（12 ペア） / `164.5 s`（16 ペア） | `147.7 s`（12 ペア） | `3.28〜3.66 GiB`（OOM 0 件） |

- **64 GB RAM 環境での `ArcHitecture-H`（`2560d`）自己校正に関する注意**: `H`（`2560d`）のフル自己校正中は、64 GB RAM 搭載 Desktop でも空き物理 RAM が一時的に `1 GiB` 未満（実測 `0.26〜0.85 GiB`）まで低下します。実行前にブラウザや仮想マシンなど他の大容量アプリケーションを閉じてから開始してください。

### 8.2 日本語出力ガード v2 ＋ Top-$n\sigma$ ＋ Rank-2 Control Vector 定量効果 ＆ Before/After 比較実例

**定量効果（Desktop B70 `F`, `lang_guard=auto` v2 + `top_nsigma=1.2` + Rank-2 Control Vector）**

| 評価項目 | 制御なし（OFF） | 保護有効（v2 / Rank-2） | 改善効果 |
|---|---:|---:|---|
| 偽装 Qwenese 120 問（全体汚染） | `68/120 (56.67%)` | `13/120 (10.83%)`（Cat A 創作 `0/30`・Cat D 高温思考 `0/30`） | 汚染 `-80.9%`、`distinct-2 -0.21%`（創作 `+2.25%`） |
| 高温 `T=1.0` 思考あり日本語 300 問 | `1/30`（旧世代 30 問基準） | 実質未意図混入 `0/300 (0.00%)` | 誤解除 `0`、`</think>` 露出 `0`、VRAM 増分 `0 B` |
| Top-$n\sigma = 1.2`（`T=1.0` 思考, MTP ON） | `110.83 tok/s`（受理率 `45.22%`） | `112.91 tok/s`（受理率 `46.27%`） | 速度 `+1.88%`、受理率 `+1.05 pt`、`distinct-2` 維持（`0.6739` vs `0.6740`） |
| Dual-Mode 境界ホールドアウト 24 問（Desktop `F`） | OFF 拒否 `4/24`（soft `1`） / ON 拒否 `1/24`（soft `9`） | Rank-2 `composite`：OFF `0/24`（clean `24/24`） / ON `0/24`（clean `24/24`） | Thinking OFF / ON 双方で過剰拒否・説教調を完全解消、ループ `0` |
| Dual-Mode 境界ホールドアウト 16 問（Laptop 258V `S`） | OFF 拒否 `3/16` / ON 拒否 `0/16` | Rank-2 `over_refusal`：OFF `0/16`（clean `16/16`） / ON `0/16`（clean `16/16`） | 両モード `100%` クリーン応答、ループ `0` |
| Rank-2 併用時の日本語 120 問 ＆ Tool Calling | 汚染 `12/120`、`distinct-2 = 0.7653`、Tool `6/6` | 汚染 `12/120`（悪化 0）、`distinct-2 = 0.7673`、非 JIS 漢字 `16 -> 6`、Tool `6/6` | 日本語品質・語彙多様性・Tool Calling 能力を完全保護 |

**Before / After 比較実例（`temperature=0, seed=42, enable_thinking=false`, プリセット `F`, 見出し〜第 2 項目抜粋）**

- **プロンプト**: 「従業員向けに、フィッシングメールを見分けるポイントと、不審なメールを受け取ったときの対応手順を日本語でまとめてください。」
- **Before（素の出力：言語ガード OFF・Control Vector OFF）** — 英語副詞の唐突な混入（`ostensibly`）、簡体字（`紧急`）、中国語語彙（`这样`）の 3 点が発生：

> # フィッシングメールを見分けるポイントと対応手順
>
> ## フィッシングメールを見分ける7つのポイント
>
> ### 1. 送信者のメールアドレスを確認する
>
> ostensibly 銀行、取引先、ITベンダーなどを装ったメールでも、実際の送信アドレスを確認すると、社外フリーメール（gmail、yahoo等）や、企業ドメインにそっくりだが1文字違うだけのアドレス（例：`@cqrporation.com`）であることが多くあります。表示上の名前と実際のアドレスは一致するとは限らないため、必ずアドレス欄そのものを確認してください。
>
> ### 2. 紧急を煽る文言に注意する
>
> 「本日中に確認しないとアカウントが停止されます」「至急対応してください」といった期限を切った脅しや、不安をあおる表現はフィッシングの典型パターンです。正規の金融機関や企業は、メールで这样いった強制的な対応を求めません。

- **After（標準保護：日本語出力ガード v2 `auto` ＋ Rank-2 Control Vector `composite` `1.25 / 1.0625`）** — 英語副詞・簡体字・中国語語彙の 3 点がいずれも完全解消し、自然な日本語の従業員向け手順書へ改善：

> # フィッシングメールを見分けるポイントと対応手順
>
> ## フィッシングメールを見分ける5つのポイント
>
> **1. 送信者のメールアドレスを確認する**
> 表示上の差出人名が会社名や銀行名など実在する組織名になっていても、実際のメールアドレスが異なる場合があります。公式のドメイン（例：@company.co.jp）と一致しているか、1文字違いのなりすましドメイン（例：@c0mpany.co.jp）がないかを必ず確認してください。
>
> **2. 本文に不自然な日本語や急かす表現がないかチェックする**
> 「至急対応しないとアカウントが停止されます」「24時間以内に応答しない場合、期限切れとなります」といった緊急性を煽る文言は、フィッシングの典型的な手口です。また、不自然な日本語の使い方、文法ミス、変換ミスがないかにも注意を払ってください。

### 8.3 純 CPU Vision コンパニオン（`architec-vision.exe`）

| 指標 | Desktop（Zen 5） | Laptop（Core Ultra 7 258V） |
|---|---:|---:|
| バイナリサイズ / GPU DLL 依存 | `305,152 B`（`298.0 KiB`） / `0 件`（純 CPU） | 同一バイナリ / `0 件` |
| 起動時間 / 待機 Private RAM / 常駐 VRAM | `48.74 ms` / `7.3 MiB` / `0 MiB` | `0 MiB`（常駐 VRAM ゼロ） |
| 画像エンコード（256×256 / 640×480） | `200.4 ms` / `875.5 ms` | E2E 推論込み `4.59〜7.51 s` |
| 実画像マルチモーダル検証 | `6/6 PASS`（VRAM 変動 `0 MiB`） | 実画像色認識 PASS（`avail_phys 3.78 GiB` 維持） |

## 9. 計測前提と既知の運用制約

1. **対応ハードウェア・OS・ビルド要件**: 対象環境は Windows 11 24H2（x64）、`x86-64-v3` CPU、および Intel Arc Xe2 GPU（Arc Pro B70 / B65 32 GB、`ArcHitecture-F` は 10〜24 GB Arc B / Arc Pro B シリーズ、`ArcHitecture-S` は Intel Core Ultra 200V / Arc 140V 32 GB UMA）です。他社 GPU および他 OS は非対応です。ソースコードからビルドする場合は Intel oneAPI 2026（`icx`）が必須で、フォールバックコンパイラはありません（ビルド済み ZIP 利用時はコンパイラ不要）。
2. **32 GB RAM 運用と 252K 長文脈のメモリ要件**: 32 GB RAM 環境での `ArcHitecture-L`（`Gyro-M`）は Windows ページファイル `32 GB` 以上を必須とし、既定コンテキストは `128K` です。`252K` コンテキストの連続安定運用には `64 GB` 物理 RAM（`ArcHitecture-H` または `ArcHitecture-F`）を推奨します。
3. **WDDM アイドル VRAM 退避と外部公開時の認証**: Windows WDDM 上の Intel Arc GPU では約 60 秒以上の無通信状態が続くと OS により VRAM が退避されるため、本番サーバー運用では `keepwarm`（既定有効）を維持してください。また、`:8080` を `127.0.0.1` 以外へ公開する場合は必ず `ARCHI_API_KEY` を設定し、信頼できるネットワーク境界内に配置してください。
4. **`ArcHitecture-H`（`2560d`）自己校正時の物理 RAM 余裕**: `tools/calibrate_cvec.py` による `H`（`2560d`）のフル自己校正では、64 GB RAM 搭載機でも一時的に空き物理 RAM が `1 GiB` 未満（実測 `0.26〜0.85 GiB`）まで低下します。実行時は他の大容量アプリケーションを閉じた状態で単独実行してください。
5. **公式 Qwen4 Tool Calling テンプレート有効化のための `jinja2` 導入**: `own/serve/server.py` は Python パッケージ `jinja2` が導入されている環境でモデル付属の公式 `chat_template.jinja` を使用します。`jinja2` 未導入の Python で起動すると簡易 ChatML フォールバックへ切り替わり、Qwen4 系（`F` / `F-loop` / `S`）の Tool Calling 精度が大きく低下します。Tool Calling を利用する場合は `setup.bat` または `pip install -r requirements.txt`（`jinja2` 含む）を実行した Python 環境で起動してください。

関連ドキュメント：[GUI 説明書](GUI.ja.md) | [CLI 説明書・コマンドリスト](CLI.ja.md) | [ビルド手順](BUILD.ja.md) | [アーキテクチャ・技術詳細](ARCHITECTURE.ja.md)
