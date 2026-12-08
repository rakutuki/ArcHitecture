<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: LGPL-3.0-or-later AND MIT -->
# ArcHitecture-core

[English](README.md) | **日本語**

![License: LGPL-3.0+ & MIT](https://img.shields.io/badge/license-LGPL--3.0%2B%20%26%20MIT-green)
![External libs: 0](https://img.shields.io/badge/external%20libraries-0-brightgreen)
![Bundled DLLs: 0](https://img.shields.io/badge/bundled%20DLLs-0-brightgreen)
![Hardware: Arc Pro B70 + Zen 5](https://img.shields.io/badge/hardware-Intel%20Arc%20Pro%20B70%20%2B%20AMD%20Zen%205-blue)

## 概要

**ArcHitecture-core** は、単一の構成だけを対象にした自己完結型の LLM 推論エンジンです（二層ライセンス: `LGPL-3.0-or-later` と `MIT`）。対象は **AMD Zen 5（AVX-512 / VNNI / VBMI）＋ Intel Arc Pro B70（32 GB、Xe2）＋ Windows 11 24H2** の組み合わせで、OpenAI 互換 API を `:8080` で提供します（SSE ストリーミング、Tool Calling、Vision）。

## 主な特徴（Highlights）

- **自己完結。** エンジン全体は `LGPL-3.0-or-later`（GPLv3 Section 7 追加許諾つき）、独立して自作したコンポーネントは `MIT` です。外部ライブラリのリンクは 0、`FetchContent` は 0、`third_party/` は 0、同梱する外部 DLL は 0 です。
- `architec.exe` は 28.41 MiB で、オフラインで 89.05 s でビルドできます。
- `architec-vision.exe` は 278.0 KiB の純 CPU 実装で、常駐 VRAM は 0 です。
- 自己完結テストは 30/30 PASS です。
- 実測スループットは、32K コンテキストのデコードで約 82〜103 tok/s、252K で約 77〜80 tok/s です（詳細は後述）。

## クイックスタート（Windows）

リポジトリのルートで、次の順にスクリプトを実行します。

```bat
setup.bat
build.bat
download_model.bat
start.bat
```

`setup.bat` は環境を診断し、`.venv` を作成して、`build.bat` と `download_model.bat` を呼び出すウィザードです。ビルド済みバイナリの ZIP（`bin\architec.exe` を含む）を使う場合は、ビルドが自動的に省略されます。

```bat
setup.bat
start.bat
```

`setup.bat` のフラグ:

- `--check-only`: 診断のみを行います。
- `--skip-build`: ビルドを省略します。
- `--skip-model`: モデルの取得を省略します。
- `--yes`: 確認の入力を求めません。

想定モデルは `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` です。`IQ3_S` の 2 シャードと `mmproj` を取得し、パックの生成と `mmproj` の Q8_0 変換は自動で行われます。推奨空き容量は約 140 GB です。`start.bat` の起動後は、`http://127.0.0.1:8080/v1` に OpenAI 互換クライアントから接続できます。

## ArcHitecture-H（汎用 x86-64-v3 ＋ Arc Pro B70 / B65）

既定ビルド（`generic-x86_64-v3`、`build.bat`）は AVX-512 を前提にしません。AVX-512 を持たない Intel Core Ultra などの x86-64-v3 CPU で動作し、AVX-512 / AVX-VNNI / AVX2 のカーネルを実行時に CPUID で自動選択します。Zen 5 向けビルドは `build.bat --preset zen5-b70-native` で引き続き使えます。Intel Arc Pro B65（32 GB）は動的プローブ経路による互換設計済みで、実機での検証はまだありません。**実機テストにご協力いただける方を募集しています。** 詳細は [docs/BUILD.md](docs/BUILD.md)（英語）を参照してください。

## ArcHitecture-L（32 GB RAM 省 DRAM プロファイル）

同一バイナリのまま、**32 GB RAM**（**Windows ページファイル 32 GB 以上**＝総コミット上限 56 GiB 以上が前提）＋ Intel Arc Pro B70 / B65（32 GB）環境での動作に対応しています。推奨モデルは **Gyro-M**（`TQ2_T`＋Hadamard 回転＋51B Engram `Q8_0`、`experts.bin` 29.88 GiB）です。

- **自動検出と GUI v1.4.0**：起動時の物理 RAM が `<= 40 GiB` の場合、エンジンが自動的に `memory profile=low-ram-32g`（`pin_budget_gib=1.0`, `os_headroom_gib=6.5`, `trim_ws=true`；環境変数 `ARCHI_LOW_RAM_PROFILE=0|1` や `STRATA_ARENA_PIN_BUDGET_GIB` で上書き可）を適用します。GUI ランチャー（`architec-launcher.exe` v1.4.0）は **既定 128K コンテキスト**（`--max-context 131072`）・`--conversation-cache-mib 512` を自動適用し、Gyro-M パックも自動認識します。
- **32 GB バルーン模擬実測結果（Gyro-M、128K 既定／252K）**：
  - **128K 既定（検証 3 構成すべて PASS）**：`auto-c512`（`pin=1.0 GiB`, `conv-cache=512 MiB`）で 4K デコード床 **79.07 tok/s**、83K デコード床 **70.57 tok/s**（64 GB 本線比 **86.3%**）、83K TTFT 床 **41.56 s**、最小空き物理 RAM **2.00 GiB**、仮想 32 GB コミット **40.59 GiB**、WDDM Shared GPU ピーク **2.00 GiB**、最小空き VRAM **980 MiB**（`18,966` スロット常駐）、`smoke 5/5`（5.70 s）、緊急解放・クラッシュ **0 件**。`pin=0`（`pin0-c512`）では最小空き RAM **2.62 GiB**、83K デコード床 **74.01 tok/s**（本線比 **90.5%**）を達成しました。
  - **252K（設定可・32 GB 環境では実験的）**：227K トークン単発入力はデコード **69.97〜71.63 tok/s**（TTFT 83.8〜85.0 s、キャッシュヒット率 100%）で応答し、4.1 GiB の会話スナップショットも RAM ゲートにより安全にディスク退避されました。一方で物理 RAM 空きが **1.29 GiB** まで低下（125.2 s 時点で安全解放発動）し大量ページフォルト（`6.52M`）が発生します。**32 GB RAM 環境では 128K を既定とし、252K を継続利用する場合は 64 GB RAM を推奨します。**

## 対象ハードウェアと動作要件

| 項目 | 要件 |
|---|---|
| CPU | 汎用 x86-64-v3 CPU（AVX2 ＋ FMA ＋ F16C。`ArcHitecture-H` の既定ビルド。AVX-512 / AVX-VNNI / AVX2 は実行時に自動選択）。または AVX-512 / VNNI / VBMI を備えた AMD Zen 5（`build.bat --preset zen5-b70-native`） |
| RAM | **64 GB 推奨**（252K コンテキスト、`UD-IQ4_XS` / `IQ3_S`、測定は DDR5-5600 で実施）。**32 GB** は `ArcHitecture-L` で対応（**Windows ページファイル 32 GB 以上必須**、`Gyro-M`・**既定 128K**） |
| GPU | Intel Arc Pro B70、32 GB、Xe2（実測済み）。Intel Arc Pro B65、32 GB は互換設計済み（実機テスト協力を募集中） |
| OS | Windows 11 24H2 |
| ツールチェーン（ビルド時のみ） | Intel oneAPI 2026（`icx`）、CMake、Ninja |
| Python | 3.11 以上（serve 層とモデル用ツール） |

上記以外のハードウェア（x86-64-v3 未満の CPU、Intel Arc Pro B70 / B65 以外の GPU）は対象外です。

## アーキテクチャ概要

- `own/`: 自作の SYCL/Xe2 GPU カーネル、Zen 5 CPU カーネル、HostArenaPager、ExpertCache、prefill/decode ランタイム、投機的デコード、GGUF リーダ/逆量子化、Python 製の `:8080` サーバ（`own/serve/`）。
- `include/archi/`: 公開する `archi::` の型とインターフェースの宣言。
- `engine/`: `archi::` のインターフェースを `own/` に結びつける C++/SYCL の翻訳単位。
- `tests/`: 自己完結のホスト、CPU、B70 GPU 向けテストスイート。
- `tools/`: 監査スクリプトとモデル準備スクリプト。
- `ACZ1` コーデック（`own/runtime/conv_disk_codec_b70.hpp`）: ツリー内に持つ会話フォルダ用コーデック（バイトシャッフル＋LZ4 風ブロックコーダ）。
- `architec-vision`: 純 CPU の vision ランナー。GPU や SYCL には依存しません。

## 実測ベンチマーク（Verified Benchmarks）

測定環境: Windows 11 24H2、AMD Zen 5（16C/32T）、Intel Arc Pro B70 32 GB、64 GB DDR5-5600、Intel oneAPI 2026 `icx` ＋ Ninja。

**バイナリ**

| 項目 | `architec.exe` | `architec-vision.exe` |
|---|---|---|
| バージョン | `architec-core-1.0.0` | `architec-vision-core-1.0.0` |
| サイズ | 28.41 MiB（29,786,624 B） | 278.0 KiB（284,672 B） |
| クリーンビルド | 89.05 s（オフライン） | 3.66 s |
| その他 | SPIR-V デバイスイメージ 92 個、92/92 が有効（`ContractionOff` 13/275） | 起動 48.74 ms、アイドル時の Private RAM 7.3 MiB、画像 5 枚処理後 295.2 MiB、エンコード 200.4 ms（256x256）/ 875.5 ms（640x480） |

**テキスト推論**（Qwen3.8-Flash-Next IQ3_S、投機ウィンドウ `spec=4`、`kv=int8`）

| 指標 | 32K コンテキスト | 252K コンテキスト |
|---|---|---|
| コールド prefill | 12.85 s | 83.19 s |
| デコード | 82.3 tok/s（E2E）、102.8 tok/s（稼働中サーバでの確認値） | 約 77〜80 tok/s |
| 自作カーネルの GPU 占有率（`R_all`） | 97.0% | 98.4% |

その他: ウォーム起動は約 4.2〜4.3 s、空き VRAM は約 1,030 MiB（キャッシュ済み expert スロット 11,513〜11,520 個）、Private RAM のピークは約 37.0 GiB です。

テスト: 30/30 PASS。内訳に `archi_zero_deps_test` 5,492/5,492 と `archi_vision_test` 775/775 を含みます。

## ライセンス

二層構成です（[LICENSE](LICENSE) を参照）。

- **レイヤー 1: エンジン全体（`architec.exe`）**: `LGPL-3.0-or-later`。GNU GPL version 3 の Section 7 追加許諾（Intel oneAPI、Windows UCRT、MSVC ランタイムライブラリとのリンク）つきです。全文: [LGPL-3.0](COPYING.LESSER)、[GPL-3.0](COPYING)。
- **レイヤー 2: 独立して自作したコンポーネント**（`architec-vision`、`own/serve/`、`tools/`、`ACZ1` コーデック、Zen 5 CPU traits、`.bat` ランチャー、設定例）: `MIT`（[own/LICENSE](own/LICENSE)）。

## 由来と謝辞（Acknowledgments & Origin）

ArcHitecture-core は、次の 2 つの上流プロジェクトの成果の上に成り立っています。作者の皆様に感謝します。

- **Strata**（MIT、Copyright (c) 2026 Niko1221 and the Strata contributors）
- **XeStrata**（LGPL-3.0-or-later ＋ GPLv3 Section 7 追加許諾、Copyright (C) 2026 MistVVK and the XeStrata contributors。Strata の移植）

本プロジェクトはこれらを単一の環境（AMD Zen 5 ＋ Intel Arc Pro B70、Windows 11 24H2）向けに再構成し、大半のコンポーネントを独自実装に置き換えています。外部ライブラリのリンクは 0、同梱する外部 DLL も 0 です。ggml 由来の内容は、仕様で固定された定数表とブロックレイアウトだけで、`own/kernels/iq_ggml_grids_mit.hpp`（MIT、Copyright (c) 2023-2026 The ggml authors、実装ロジックは 0 行）に隔離しています。詳細は [NOTICE](NOTICE) と [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

## ドキュメント一覧

- [English README](README.md)
- [ビルドガイド（英語）](docs/BUILD.md)
- [利用・ベンチマークガイド（英語）](docs/USAGE_AND_BENCHMARKS.md)
- [変更履歴](CHANGELOG.md)
- [NOTICE](NOTICE)
- [LGPL-3.0](COPYING.LESSER)
- [GPL-3.0](COPYING)
- [サードパーティ通知](THIRD_PARTY_NOTICES.md)
- [LICENSE](LICENSE)
