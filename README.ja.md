<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: LGPL-3.0-or-later AND MIT -->
<p align="left">
  <img src="assets/icon_master.svg" alt="ArcHitecture icon" width="76" height="76" align="left" hspace="14" />
</p>

# ArcHitecture-core

[English](README.md) | **日本語**

![License: LGPL-3.0+ & MIT](https://img.shields.io/badge/license-LGPL--3.0%2B%20%26%20MIT-green)
![External libs: 0](https://img.shields.io/badge/external%20libraries-0-brightgreen)
![Bundled DLLs: 0](https://img.shields.io/badge/bundled%20DLLs-0-brightgreen)
![Hardware: Arc Pro B70/B65 + Arc B570/B580 (F) + x86-64-v3/Zen 5](https://img.shields.io/badge/hardware-Intel%20Arc%20Xe2%20%2B%20x86--64--v3%2FZen%205-blue)

## 概要

**ArcHitecture-core v1.5.0** は、**Windows 11 24H2 ＋ Intel Arc Xe2 GPU** および **汎用 x86-64-v3 CPU**（実行時に **AMD Zen 5 AVX-512 / VNNI / VBMI**・AVX-VNNI・AVX2 を自動選択）を対象にした自己完結型の LLM 推論エンジンスイートです（二層ライセンス: `LGPL-3.0-or-later` と `MIT`）。

- **本線 ＆ `ArcHitecture-H`**（`architec.exe`）：**64 GB RAM ＋ Intel Arc Pro B70 / B65（32 GB）** で `Qwen3.8-Flash-Next`（`UD-IQ4_XS` / `IQ3_S`）を **252K コンテキスト** で高速稼働（日本語純度 `0/330`・Tool/JSON/Vision `100%` の推奨既定）。
- **`ArcHitecture-L`**（`architec.exe`）：**32 GB RAM**（ページファイル 32 GB 以上）＋ B70 / B65（32 GB）で `Gyro-M`（`TQ2_T`＋Hadamard）を **既定 128K** で稼働。
- **`ArcHitecture-F` ＆ `F-loop`**（`architec-q4.exe`）：専用派生エンジンにより **`Qwen4-35B-A3B`**（`UD-Q4_K_XL`＋単独 `engram-Q8_0`）を **32 GB RAM ＋ 10 GB VRAM**（Intel Arc B570 模擬：**92.3〜100.5 tok/s**）の省環境から、**Intel Arc Pro B70 32 GB** での **内蔵 `blk.40` MTP（+50.3%, 140.6 tok/s）**・**`--batch auto` 64K 4 並列（209.2 tok/s）／128K 3 並列（211.2 tok/s）**・任意の **Adaptive Looped Core（`--loop-adapter`, `commit_p1` 1×KV キャッシュ, `Auto` Gear）** まで 1 バイナリで自動スケール。

すべてのエンジンで OpenAI 互換 `:8080` API（SSE ストリーミング、Tool Calling、Vision、厳格 `json_schema` 構造化出力、`/v1/conversations`、`/v1/tokenize`、任意 `ARCHI_API_KEY` 認証）と純 Win32 GUI ランチャー（`architec-launcher.exe`）を共有します。

## 主な特徴（Highlights）

- **完全自己完結。** エンジン全体（`architec.exe`, `architec-q4.exe`）は `LGPL-3.0-or-later`（GPLv3 Section 7 追加許諾つき）、独立自作コンポーネント（`architec-vision`、`architec-launcher`、`own/serve/`、`tools/`、`ACZ1` コーデック、CPU traits 等）は `MIT` です。外部ライブラリリンク 0、`FetchContent` 0、`third_party/` 0、同梱 DLL 0、同梱 `.gguf` 0。
- **`architec.exe`（`architec-core-1.5.0`）**: 約 28.52 MiB、オフラインクリーンビルド約 89.9 s（既定 `generic-x86_64-v3`；`engine/` 0 行改変・SPIR-V `13,315,068 B` 1 バイト一致・`ContractionOff 13/275`）。
- **`architec-q4.exe`（`architec-q4-1.5.0`）**: 約 29.14 MiB、`Qwen4-35B-A3B` 専用派生エンジン。`engine_q4/` 選択的クリーン分離・Q4 汎用 CPU 5 TU の `x86-64-v3` 化・`D1-2` 融合・全常駐ゼロドアベル並列グラフ（64K 4 並列 **209.2 tok/s**／128K 3 並列 **211.2 tok/s**）・**Adaptive Looped Core（`F-loop`：`commit_p1` 1×KV キャッシュ・最適化 `Auto` Gear 102.2 tok/s / 4 並列 138.6 tok/s・OFF 時追加 VRAM 0 B＆0-ULP 一致）**・冷 JIT 4 並列無停止フォールバック・Arc B / Pro B 全製品（10–32 GB）プリセット・128K/252K 収容・内蔵 MTP・Language Guard・Top-$n\sigma$・並列分離 Control Vector を一体提供。
- **`architec-vision.exe`（`architec-vision-core-1.3.0`）**: 約 298.0 KiB の純 CPU 実装（3 ISA 自動選択、常駐 VRAM 0、Qwen3.8 / Qwen4 両 `mmproj` 対応）。
- **`architec-launcher.exe`（`architec-launcher-1.3.0`）**: 約 0.92 MiB の純 C++20＋Win32 GUI ランチャー（外部 DLL 0・GPU DLL 0、自作マルチサイズアイコン内蔵、ライブメトリクス・URL コピー・会話スナップショット管理・4 モデル選択導入＆進捗バー・起動前 Control Vector GGUF 次元/層範囲検証、`.bat` 起動と完全両立）。
- **検証済み 4 モデル**: `UD-IQ4_XS`（64 GB Qwen3.8）、`IQ3_S`（64 GB Qwen3.8）、`Gyro-M`（32 GB Qwen3.8 `ArcHitecture-L`）、`Qwen4-35B-A3B`（`UD-Q4_K_XL`＋`engram-Q8_0`, 10〜32 GB VRAM `ArcHitecture-F`）。
- **自己完結テスト**: 非 AVX-512 x86-64-v3 実機で CTest 43/43 PASS（既定 AVX-VNNI・強制純 AVX2 とも不正命令 0 件）＋ Desktop Zen 5 / B70 GPU フルスイート＆Python 353+ テスト全通過。

## クイックスタート（Windows）

リポジトリのルートで次の順にスクリプトを実行するか、**`architec-launcher.exe`** を起動して GUI から環境診断・ビルド・4 モデル導入・起動を行えます。

```bat
setup.bat
build.bat
download_model.bat
start.bat
```

ビルド済みバイナリ ZIP（`bin\architec.exe`, `bin\architec-q4.exe`, `bin\architec-vision.exe`, `bin\architec-launcher.exe` を同梱）を使う場合はビルドが自動省略されます。

```bat
setup.bat
start.bat
```

`download_model.bat` は 4 モデルに対応しています（引数なしで対話選択・Enter で `auto`、スクリプトからは `download_model.bat --model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b}` または `python tools\prepare_model.py --list-models`）：

| `--model` | 取得元 / エンジン | 構成 | 推奨 RAM / VRAM / コンテキスト |
|---|---|---|---|
| `ud-iq4-xs` | `unsloth/Qwen3.8-Flash-Next-GGUF` (`architec.exe`) | 4 シャード（`data\models\ud_iq4_xs\`） | 64 GB / 32 GB / 252K（最高品質） |
| `iq3-s` | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (`architec.exe`) | 2 シャード（`data\models\`） | 64 GB / 32 GB / 252K（高速標準） |
| `gyro-m` | `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF` (`architec.exe`) | 単一 GGUF（`data\models\gyro_m_tq2_0\`） | 32 GB / 32 GB / 128K（`ArcHitecture-L`） |
| `qwen4-35b-a3b` | `unsloth/Qwen4-35B-A3B-GGUF` (`architec-q4.exe`) | `UD-Q4_K_XL` Shard 1 ＋単独 `engram-Q8_0` ＋固有 `mmproj` | **32 GB / 10〜32 GB** / 64K（`ArcHitecture-F`） |

起動後は `http://127.0.0.1:8080/v1` に OpenAI 互換クライアントから接続できます。

## ArcHitecture-F（`Qwen4-35B-A3B`：10 GB 省環境〜B70 4 並列＆MTP）

`architec-q4.exe` は **`UD-Q4_K_XL`（Shard 1 `23.02 GiB`）＋単独 `engram-Q8_0`（`20.27 GiB`, `--ple-io direct` 既定）** に一本化した専用派生エンジンです（既存 `architec.exe` 0 行改変）：

- **省環境 10 GB VRAM / 32 GB RAM（Intel Arc B570 模擬）**：`--vram-budget-mib 9728` で 64K コンテキストが MTP OFF **`92.31 tok/s`**・MTP ON **`100.51 tok/s`**（実消費 VRAM `8.46 GiB`、`2,457` スロット、`smoke 5/5`、OOM 0）で稼働。5 GB 超低 VRAM 模擬でも `plan_mtp_admission` が自動で MTP OFF フォールバックします。
- **内蔵 `blk.40 Q5_K` MTP（B70 32 GB）**：別ダウンロード不要で本体 GGUF から直読み（追加 VRAM わずか `+682 MiB`、空き `7.56 GiB`）。AB/BA 全体 **`93.53 → 140.57 tok/s (+50.29%)`**（コード **`166.09 tok/s / +78.52%`**・長文 8K **`181.82 tok/s / +84.65%`**・英語 **`+37.61%`**・日本語 **`+20.11%`**、受理率 `58.50%`、OFF 時 0-ULP 一致）。
- **`--batch auto` 4 並列（B70 32 GB）**：全 `10,240` エキスパート常駐を維持したまま自動 4 スロット化（残余 VRAM `3.77 GiB`）、総スループット `C=1: 79.06` → `C=2: 114.93 (1.45x)` → `C=3: 171.50 (2.17x)` → **`C=4: 183.89 tok/s (2.33x)`**、異種混在 4 並列で混線 0。10 GB VRAM では `--batch auto`/`--batch 4` とも自動で 1 スロットへ安全フォールバック（`97.71 tok/s`）。
- **日本語安定化 ＆ ランタイム制御**：
  - **Qwen4 Language Guard（`--lang-guard auto`）**：Layer 0 328 字部首正規化＋Jinja 思考分離＋30.3 KiB GPU 文脈ソフト減算（追加 VRAM `0 MiB`）で、日本語 300 問の混入率を **`50.33% → 1.33%`**（実質異言語混入 **`0/300`**、`</think>` 露出 `0/1,200`、外国語解除 `27/27`）へ抑制。
  - **Top-$n\sigma$ sampling（`--top-nsigma`, 既定 `-1.0` OFF）**：思考あり高温 `T=1.0` 時の推奨値 **`1.2`**（`--lang-guard auto` 併用）で混入 **`0/25 (0.00%)`**・速度 **`+1.88%`**・MTP 受理率 **`+1.05 pt`**・創作多様性（`distinct-2 = 0.6739`）完全維持を実証。
  - **Control Vector (R2)**：`--batch auto` 4 並列での行別スケール完全分離（`project`/`add` とも `off_exact 3/3`・`on_exact 3/3`・`cross_leak 0`）＋1D `[2048]`/40 層安全ガード（Q4 推奨層範囲 **`4..36`**）。

## ArcHitecture-H ＆ ArcHitecture-L

- **`ArcHitecture-H`（汎用 x86-64-v3 ＋ Arc Pro B70 / B65）**：既定ビルド（`generic-x86_64-v3`）は AVX-512 非搭載 CPU（Intel Core Ultra 等）でも動作し、実行時 CPUID で AVX-512 / AVX-VNNI / AVX2 を自動選択します。Arc Pro B65（32 GB）は動的プローブ互換設計済み（実機テスト協力募集中）。
- **`ArcHitecture-L`（32 GB RAM 省 DRAM プロファイル）**：物理 RAM `<= 40 GiB`（Windows ページファイル 32 GB 以上前提）で自動適用され、`Gyro-M` 128K 既定で 83K デコード床 **`74.01 tok/s`**（64 GB 本線比 90.5%）・最小空き物理 RAM `2.62 GiB`・`smoke 5/5` を達成。

## 対象ハードウェアと動作要件

| 項目 | 要件 |
|---|---|
| CPU | 汎用 x86-64-v3 CPU（AVX2＋FMA＋F16C。AMD Zen 5 AVX-512 / VNNI / VBMI は実行時自動選択） |
| RAM | **64 GB 推奨**（Qwen3.8 252K）；**32 GB 対応**（`ArcHitecture-L` `Gyro-M` 128K［ページファイル 32 GB 以上必須］および `ArcHitecture-F` `Qwen4-35B-A3B` 64K） |
| GPU | Intel Arc Pro B70 32 GB Xe2（実測済み）、Intel Arc Pro B65 32 GB（互換設計）、`ArcHitecture-F` は **10〜12 GB Xe2 GPU**（Arc B570 / B580 模擬検証済み）にも対応 |
| OS | Windows 11 24H2 |
| ツールチェーン（ビルド時のみ） | Intel oneAPI 2026（`icx`）、CMake 3.24+、Ninja |
| Python | 3.11 以上 |

## 実測ベンチマーク（Verified Benchmarks）

測定環境: Windows 11 24H2、AMD Zen 5（16C/32T）、Intel Arc Pro B70 32 GB、64 GB DDR5-5600、Intel oneAPI 2026 `icx` ＋ Ninja（`generic-x86_64-v3` 単一バイナリ）。

**バイナリ（v1.5.0；リリースビルド検証済み）**

| 項目 | `architec.exe` | `architec-q4.exe` | `architec-vision.exe` | `architec-launcher.exe` |
|---|---|---|---|---|
| バージョン | `architec-core-1.5.0` | `architec-q4-1.5.0` | `architec-vision-core-1.3.0` | `architec-launcher-1.3.0` |
| サイズ | 約 28.52 MiB | 約 29.14 MiB | 約 298.0 KiB | 約 0.92 MiB |
| 特徴 | SPIR-V 92 個（`13,315,068 B`, `ContractionOff 13/275`）、同梱 DLL 0 | SPIR-V（`ContractionOff 13/275`）、MTP＋4 並列＋Top-$n\sigma$＋Adaptive Looped (`F-loop`)、同梱 DLL 0 | 純 CPU・3 ISA 自動選択・GPU DLL 0・常駐 VRAM 0 | 純 C++20＋Win32・外部/GPU DLL 0・F-loop 設定対応 |

**テキスト推論サマリー**

| モデル / エンジン | 環境 / 条件 | コンテキスト | 実測スループット | VRAM 状態 |
|---|---|---|---|---|
| `Qwen3.8 UD-IQ4_XS` (`architec.exe`) | 64 GB + B70 32 GB (`spec=4`) | 32K / 252K | **81.8 / 76.8 tok/s**（Prefill 13.77 / 86.48 s） | 空き ~1,101 MiB（`9,330` 枠） |
| `Qwen3.8 IQ3_S` (`architec.exe`) | 64 GB + B70 32 GB (`spec=4`) | 32K / 252K | **82.3 / 77〜80 tok/s**（Prefill 12.85 / 83.19 s） | 空き ~1,030 MiB（`11,513` 枠） |
| `Qwen3.8 Gyro-M` (`architec.exe`) | 32 GB + B70（`ArcHitecture-L`） | 128K (83K) | **74.01 tok/s**（4K: 80.36 tok/s） | 空き 980 MiB（`18,966` 枠） |
| `Qwen4-35B-A3B UD-Q4_K_XL` (`architec-q4.exe`) | 64 GB + B70 32 GB（MTP ON, 1 並列） | 64K | **140.57 tok/s**（+50.3%、コード 166.1 / 8K 181.8） | 空き 7,737 MiB（`10,240` 枠） |
| `Qwen4-35B-A3B UD-Q4_K_XL` (`architec-q4.exe`, `F`) | 64 GB + B70 32 GB（`--batch auto`, 64K×4 / 128K×3） | 64K / 128K | **209.2 / 211.2 tok/s** 合計（128K 単発 **103.8**） | 空き 6,701 MiB @ 128K（`10,240` 枠） |
| `Qwen4-35B-A3B` Adaptive Looped (`architec-q4.exe`, `F-loop`) | 64 GB + B70 32 GB（`Auto`, MTP ON, 単発 / 4 並列） | 64K / 128K / 252K | **102.2 / 71.2 / 78.3 tok/s**（64K×4 **138.1 tok/s**） | 空き 6,698 MiB @ 128K / 4,944 MiB @ 252K（`1×` KV） |
| `Qwen4-35B-A3B UD-Q4_K_XL` (`architec-q4.exe`) | 32 GB + **10 GB B570 模擬**（MTP ON） | 64K | **100.51 tok/s**（MTP OFF: 92.31 tok/s） | 実消費 8.46 GiB（`2,457` 枠） |

## ライセンス・由来と謝辞

二層構成です（[LICENSE](LICENSE) を参照）。
- **エンジン全体（`architec.exe`, `architec-q4.exe`）**: `LGPL-3.0-or-later`（GPLv3 Section 7 追加許諾つき）。全文: [LGPL-3.0](COPYING.LESSER)、[GPL-3.0](COPYING)。
- **独立自作コンポーネント**（`architec-vision`、`architec-launcher`、`own/serve/`、`tools/`、`ACZ1` コーデック、CPU traits、`.bat` ランチャー、設定例）: `MIT`（[own/LICENSE](own/LICENSE)）。

本プロジェクトは **Strata**（MIT、Copyright (c) 2026 Niko1221 and the Strata contributors）および **XeStrata**（LGPL-3.0-or-later ＋ GPLv3 Section 7 追加許諾、Copyright (C) 2026 MistVVK and the XeStrata contributors）の成果を土台として再構成し、大半のコンポーネントを独自実装に置き換えています。仕様固定の定数表のみ ggml 由来（MIT、`own/kernels/iq_ggml_grids_mit.hpp`）に隔離しています。詳細は [NOTICE](NOTICE) と [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

## ドキュメント一覧

| トピック | 日本語 | English |
|---|---|---|
| 概要 | [README.ja.md](README.ja.md) | [README.md](README.md) |
| GUI ランチャー説明書 | [GUI 説明書](docs/GUI.ja.md) | [GUI Guide](docs/GUI.md) |
| CLI 説明書・コマンドリスト | [CLI 説明書・コマンドリスト](docs/CLI.ja.md) | [CLI Guide](docs/CLI.md) |
| ビルド手順 | [ビルド手順](docs/BUILD.ja.md) | [Build Guide](docs/BUILD.md) |
| 実測ベンチマーク結果 | [ベンチマーク結果](docs/BENCHMARKS.ja.md) | [Benchmarks](docs/BENCHMARKS.md) |
| クイック利用サマリー | — | [Usage and benchmarks](docs/USAGE_AND_BENCHMARKS.md) |

- [変更履歴](CHANGELOG.md)
- [NOTICE](NOTICE)
- [LGPL-3.0](COPYING.LESSER)
- [GPL-3.0](COPYING)
- [サードパーティ通知](THIRD_PARTY_NOTICES.md)
- [LICENSE](LICENSE)
