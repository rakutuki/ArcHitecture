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
![Hardware: Intel Arc Xe2 + x86-64-v3/Zen 5](https://img.shields.io/badge/hardware-Intel%20Arc%20Xe2%20%2B%20x86--64--v3%2FZen%205-blue)

**ArcHitecture-core**（`v1.17.1`）は、**Windows 11 ＋ Intel Arc Xe2 GPU**（デスクトップ向け Arc B / Arc Pro B および Core Ultra 200V 統合メモリ iGPU）向けに設計された自己完結型のローカル LLM 推論エンジン＆ネイティブ GUI ランチャーです。外部ライブラリや同梱 DLL を一切必要とせず単体で動作し、ストリーミング・`role: "developer"` 対応・Tool Calling（`｜DSML｜` 並列ツール呼び出し含む）・画像認識（Vision）・厳格な `json_schema` 構造化出力・日本語出力ガード v2・オフラインワンクリック自己校正 Control Vector（**`ArcHitecture-X`** 向け `5120d` `mHC` 4ストリーム対応含む）・アイドル時 VRAM 退避ガード・動的 DXGI 共有 GPU 上限検出＆4 層 UMA RAM 安全ガード・常駐度連動 3 プロファイル MTP 適応窓ヒステリシス・2 階層プロファイル管理（初期 5 種保護＋個人設定）・起動時ハードウェア診断＆オーバースペック警告・AI エージェント向け決定論的 PC 最適化マニュアルを備えた OpenAI 互換ローカル API（`http://127.0.0.1:8080/v1`）を提供します。

## 主な特徴

- **迷わず使える Windows GUI ＆ バッチ操作**: `architec-launcher.exe` を開くだけで、環境診断・モデルの自動ダウンロード（進捗バー付き）・サーバーの起動／停止・会話履歴の管理が 1 画面で行えます（`.bat` スクリプトによる CLI 運用にも対応）。
- **32 GB 統合メモリノート PC から 32 GB dGPU まで幅広く対応**: 32 GB VRAM 機（Arc Pro B70 / B65）での **252K 超長文推論**、10〜32 GB 離散 GPU 向け高速並列の `ArcHitecture-F` に加え、**Intel Core Ultra 200V（Arc 140V 32 GB UMA）** 向け 3 層ゼロコピー **`ArcHitecture-S`** を標準統合しています。
- **そのまま繋がる OpenAI 互換 `:8080` API**: 各種コーディングエージェント、チャット UI、OpenAI SDK からそのまま接続可能（SSE ストリーミング、Tool Calling、追加 VRAM ゼロの純 CPU Vision、`/v1/tokenize`、`/v1/conversations`、任意の `ARCHI_API_KEY` 認証）。
- **完全自己完結・ポータブル設計**: 外部ライブラリ依存 0・同梱 `.dll` 0・モデル重み同梱 0。汎用 `x86-64-v3` CPU で動作し、実行時に AMD Zen 5 `AVX-512`・`AVX-VNNI`・`AVX2` を自動選択します。

## モデル・プロファイルの選び方

お使いの PC 環境と用途に合わせて選択できます（いずれも GUI ランチャーまたは `download_model.bat` から自動導入できます。詳細な実測値は [ベンチマーク結果](docs/BENCHMARKS.ja.md) を参照）：

| プロファイル | 対応モデル（`--model`） | 推奨 PC 環境（RAM / VRAM） | 向いている用途・参考速度 ＆ Warm 起動時間 |
|---|---|---|---|
| **`ArcHitecture-H`** | `Qwen3.8-Flash-Next`（`ud-iq4-xs`） | **64 GB RAM** / 32 GB VRAM | 日本語の自然さ・Tool Calling 精度重視・**252K** 長文運用（**77〜82 tok/s**、Warm 起動 **4.4 s**） |
| **`ArcHitecture-N`** | `Qwen3.8-Flash-Next`（`iq3-s` / Normal） | **64 GB RAM** / 32 GB VRAM | 高速・品質バランス標準（`GSQ-RCO-IQ3_S`、**252K** 文脈） |
| **`ArcHitecture-L`** | `Qwen3.8 Gyro-M`（`gyro-m`） | **32 GB RAM**（ページファイル 32 GB 以上）/ 32 GB VRAM | 32 GB RAM 環境で Qwen3.8 を **128K** コンテキスト運用（**74 tok/s**、Warm 起動 **5.6 s**） |
| **`ArcHitecture-F`** | `Qwen4-35B-A3B`（`qwen4-35b-a3b`） | **32 GB+ RAM** / **10〜32 GB VRAM** | 最高速度・並列処理（単発 **141 tok/s**・4 並列 **209 tok/s**；10 GB 模擬 **101 tok/s**、Warm 起動 **3.8 s**） |
| **`ArcHitecture-F-loop`** | `Qwen4-35B-A3B` ＋ Loop アダプタ | **32 GB+ RAM** / **10–32 GB VRAM** | 数学・アルゴリズム等の難問に対する深思考モード（単発 **103 tok/s**・1×KV 省メモリ、Warm 起動 **3.8 s**） |
| **`ArcHitecture-S`** | `Qwen4-35B-A3B`（`qwen4-35b-a3b-iq4-xs`） | **32 GB 統合メモリ**（Core Ultra 200V / Arc 140V） | ノート PC 向け 3 層 UMA ゼロコピー推論（PL2 ピーク **31.2 tok/s**・PL1 17W 定常 **21.6 tok/s**・Warm 起動 **7.7 s**・**32K / 64K**・`--ephemeral` 機密モード） |
| **`ArcHitecture-X`** | `DeepSeek-V4.1-Flash-1214`（748B / `architec-x-deepseek41`） | **64 GB RAM** / 32 GB VRAM / Dual-NVMe | フラッグシップ 3 階層 748B MoE（コーディング定常最大 **21.27 tok/s**［`v1.12.0` 比 **2.63×**］・3 種平均最大 **17.11 tok/s**・日本語散文 **12.6〜15.8 tok/s**・初回ロード約 **60% 短縮**［約 104〜115 秒］・マルチターン TTFT 最大 **21.7×** 短縮；`UD-IQ1_S` P320 + MXFP8 + Compact DSpark + Direct Pinned L2 + Dynamic L1、`5120d` ControlVector、4 段階 Speed Mode、4 ステップ導入ガイド） |
| **`ArcHitecture-M5`** | `Mistral 5 Nano Preview`（`m5-nano` / `NemoChonk-Nano-95B-A7B-Preview` `MXFP4`） | **64 GB RAM**（実使用約 13〜26 GB で 35 GB+ 空き）/ 32 GB VRAM / NVMe | Hybrid `blk.40` MTP-3 ＋ `W=2..5` `WG=16 R2` Verify Graph ＋ B70 校正 4-Gear ヒステリシス ＋ ゼロ重みスクラッチ FP8 XMX Prefill ＋ `EvictionGuard` 搭載の高効率 95B-A7B MoE（`ja_prose` 最大 **82.3 tok/s**［`off` 比 `2.72×`］・Creative `T=0.85` CVec v4 ON **74.1 tok/s**［`off` 比 `2.11×`］・8 条件平均 **66.0 tok/s**・Greedy `52/52` 無損失・即答 TTFT **0.26 s**・Warm 起動 **15〜16 s**・**32K** ctx・テキスト専用・`3072d` Rank-1..6 ControlVector v4） |
| **`ArcHitecture-MG`** | `Meta Muse Glimmer 1.5`（`30B` Dense ＋ BF16 `ViT-G/14` Vision ＋ `DFlash-2`） | **32 GB+ RAM** / 32 GB VRAM | 全 VRAM 常駐 30B Dense ＋内蔵 BF16 Vision ＋ VNNI INT8 XMX ＆ `DFlash-2` `K=15/M=16` 4-Gear（アルゴリズムコード最大 **169.0 tok/s** auto［`k15` **176.0 tok/s**］・Tool JSON **97.1 tok/s**［`k15` **98.3 tok/s**］・コード **71.6 tok/s**・日本語 `T=1.0` **34.6 tok/s**・4K Prefill **1,175 tok/s**［既定 `C=1024`］・全常駐空き VRAM **11.04 GiB**・`6656d` Dual-Mode Zero-Regraph ControlVector） |

## クイックスタート（Windows）

### 方法 A: GUI ランチャーで始める（推奨）

リリースページのビルド済み ZIP を展開し、**`bin\architec-launcher.exe`** を起動します。**「環境・ビルド」** タブでモデルを選んで導入し、**「▶ サーバー起動」** を押すだけで利用開始できます。操作の詳細は [GUI 説明書](docs/GUI.ja.md) を参照してください。

### 方法 B: バッチスクリプト（CLI）で始める

**ビルド済みバイナリ ZIP** を使う場合（コンパイラ不要）：

```bat
setup.bat
start.bat
```

**ソースコードからビルド** する場合（Intel oneAPI 2026 `icx`・CMake 3.24+・Ninja が必要）：

```bat
setup.bat
build.bat
download_model.bat
start.bat
```

起動すると **`http://127.0.0.1:8080/v1`** で API サーバーが待ち受けます。各種コマンドオプションや任意のランタイム制御（日本語出力ガード・Top-$n\sigma$・Control Vector）は [CLI 説明書・コマンドリスト](docs/CLI.ja.md) を参照してください。

## 動作要件

| 項目 | 要件 |
|---|---|
| **OS** | Windows 11 24H2（x64） |
| **GPU** | Intel Arc Xe2 GPU：全プロファイル対応は **Arc Pro B70 / B65（32 GB）**、`ArcHitecture-F` は **10〜24 GB Arc B シリーズ**、`ArcHitecture-S` は **Core Ultra 200V / Arc 140V（32 GB UMA）** に対応 |
| **CPU** | 汎用 `x86-64-v3` CPU（`AVX2 + FMA + F16C`；AMD Zen 5 `AVX-512` や `AVX-VNNI` は実行時に自動適用） |
| **RAM** | **64 GB 推奨**（252K `ArcHitecture-H`）；**32 GB 対応**（`ArcHitecture-F` 64K、`ArcHitecture-S` 32 GB UMA / 32K・64K、およびページファイル 32 GB 以上での `ArcHitecture-L` 128K） |
| **Python / ビルド** | Python 3.11 以上（Intel oneAPI 2026 `icx`・CMake 3.24+・Ninja はソースからビルドする場合のみ必要） |

## ドキュメント一覧

| トピック | 日本語 | English |
|---|---|---|
| 概要（トップページ） | [README.ja.md](README.ja.md) | [README.md](README.md) |
| GUI ランチャー説明書 | [GUI 説明書](docs/GUI.ja.md) | [GUI Guide](docs/GUI.md) |
| CLI 説明書・コマンドリスト | [CLI 説明書・コマンドリスト](docs/CLI.ja.md) | [CLI Guide](docs/CLI.md) |
| ビルド手順 | [ビルド手順](docs/BUILD.ja.md) | [Build Guide](docs/BUILD.md) |
| 実測ベンチマーク結果 | [ベンチマーク結果](docs/BENCHMARKS.ja.md) | [Benchmarks](docs/BENCHMARKS.md) |
| アーキテクチャ・技術詳細 | [アーキテクチャ・技術詳細](docs/ARCHITECTURE.ja.md) | [Architecture](docs/ARCHITECTURE.md) |
| AI エージェント向け PC 最適化手順 | [AI エージェント向け PC 最適化マニュアル](docs/AI_AGENT_OPTIMIZATION_MANUAL_JA.md) | [AI Agent Manual (EN)](docs/AI_AGENT_OPTIMIZATION_MANUAL_EN.md) |

## ライセンス・由来と謝辞

ArcHitecture-core は二層ライセンス構成です（詳細は [LICENSE](LICENSE) および [変更履歴 (CHANGELOG)](CHANGELOG.md) を参照）：

- **推論エンジン全体（`architec.exe`, `architec-q4.exe`）**: `LGPL-3.0-or-later`（Intel oneAPI・Windows UCRT・MSVC ランタイムとのリンクを認める GPLv3 Section 7 追加許諾つき：[LGPL-3.0](COPYING.LESSER)、[GPL-3.0](COPYING)）。
- **独立自作コンポーネント**（`architec-ds4.exe`、`architec-ds4-vision.exe`、`architec-m5.exe`、`architec-mg.exe`、`architec-vision.exe`、`architec-launcher.exe`、`own/serve/`、`tools/`、`assets/`、`.bat` スクリプト、設定例）: `MIT`（[own/LICENSE](own/LICENSE)）。

本プロジェクトの土台となった **Strata**（MIT、Copyright (c) 2026 Niko1221 and contributors）および **XeStrata**（LGPL-3.0-or-later ＋ GPLv3 Section 7 追加許諾、Copyright (C) 2026 MistVVK and contributors）、ならびに `own/kernels/iq_ggml_grids_mit.hpp` に隔離された仕様固定の量子化定数表（MIT）の著作者である **The ggml authors** に感謝いたします。完全な帰属表示は [NOTICE](NOTICE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
