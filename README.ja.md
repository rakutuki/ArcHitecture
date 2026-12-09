<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: LGPL-3.0-or-later AND MIT -->
# ArcHitecture-core

[English](README.md) | **日本語**

![License: LGPL-3.0+ & MIT](https://img.shields.io/badge/license-LGPL--3.0%2B%20%26%20MIT-green)
![External libs: 0](https://img.shields.io/badge/external%20libraries-0-brightgreen)
![Bundled DLLs: 0](https://img.shields.io/badge/bundled%20DLLs-0-brightgreen)
![Hardware: Arc Pro B70/B65 + x86-64-v3/Zen 5](https://img.shields.io/badge/hardware-Intel%20Arc%20Pro%20B70%2FB65%20%2B%20x86--64--v3%2FZen%205-blue)

## 概要

**ArcHitecture-core** は、**Windows 11 24H2 ＋ Intel Arc Pro B70 / B65（32 GB、Xe2）** および **汎用 x86-64-v3 CPU**（実行時に **AMD Zen 5 AVX-512 / VNNI / VBMI**・AVX-VNNI・AVX2 を自動選択）を対象にした自己完結型の LLM 推論エンジンです（二層ライセンス: `LGPL-3.0-or-later` と `MIT`）。**64 GB RAM**（推奨・252K コンテキスト）と **32 GB RAM**（`ArcHitecture-L`・既定 128K）の両方に対応し、OpenAI 互換 API を `:8080` で提供します（SSE ストリーミング、Tool Calling、Vision）。

## 主な特徴（Highlights）

- **自己完結。** エンジン全体は `LGPL-3.0-or-later`（GPLv3 Section 7 追加許諾つき）、独立して自作したコンポーネント（`architec-vision`、`architec-launcher`、`own/serve/`、`tools/`、`ACZ1` コーデック、CPU traits 等）は `MIT` です。外部ライブラリのリンクは 0、`FetchContent` は 0、`third_party/` は 0、同梱する外部 DLL は 0 です。
- **`architec.exe`（`architec-core-1.3.0`）**: 約 28.52 MiB、オフラインで約 91.8 s でビルド可能（既定 `generic-x86_64-v3`；Zen 5 では AVX-512 を実行時自動選択し性能劣化なし）。
- **`architec-vision.exe`（`architec-vision-core-1.3.0`）**: 約 298.0 KiB の純 CPU 実装（3 ISA 実行時ディスパッチ：`avx512` / `avxvnni` / `avx2`、常駐 VRAM は 0）。
- **`architec-launcher.exe`（`architec-launcher-1.3.0`）**: 約 0.78 MiB の純 C++20 ＋ Win32 GUI ランチャー（外部 DLL 0・GPU DLL 0、Dark/Light テーマ、環境診断、GUI 内ビルド完結、`.bat` 起動と完全両立）。
- **検証済みモデルパック**: `UD-IQ4_XS`（64 GB 推奨；`IQ3_S` 比で PPL -21%〜-37%、32K 約 81.8 tok/s・252K 約 76.8 tok/s）、`IQ3_S`（32K 約 82〜103 tok/s・252K 約 77〜80 tok/s）、および `Gyro-M`（`TQ2_T`＋Hadamard＋51B Engram `Q8_0`、32 GB RAM `ArcHitecture-L` 向け）。
- **任意のランタイム制御機能（双方既定 OFF、OFF 時は 0-ULP・オーバーヘッド 0）**: 動的 **Language Guard**（JIS X 0213:2004 保護＋多言語入力時の自動解除）および **Runtime Control Vector**（41 層直交射影・連続スケール・GGUF 持ち込み方式／`.gguf` 非同梱）。
- **自己完結テスト**: 非 AVX-512 の x86-64-v3 実機で CTest 36/36 PASS（既定 AVX-VNNI・強制純 AVX2 とも不正命令 0 件）＋ Desktop Zen 5 / B70 GPU テストスイート全通過。

## クイックスタート（Windows）

リポジトリのルートで次の順にスクリプトを実行するか、**`architec-launcher.exe`** を起動して GUI から環境診断・ビルド・起動を行えます。

```bat
setup.bat
build.bat
download_model.bat
start.bat
```

`setup.bat` は環境を診断し、`.venv` を作成して、`build.bat` と `download_model.bat` を呼び出すウィザードです。ビルド済みバイナリの ZIP（`bin\architec.exe`、`bin\architec-vision.exe`、`bin\architec-launcher.exe` を含む）を使う場合は、ビルドが自動的に省略されます。

```bat
setup.bat
start.bat
```

`setup.bat` のフラグ:

- `--check-only`: 診断のみを行います。
- `--skip-build`: ビルドを省略します。
- `--skip-model`: モデルの取得を省略します。
- `--yes`: 確認の入力を求めません。

`download_model.bat` は 3 つのモデルに対応しています。引数なしで実行するとモデル一覧を表示して選択を求めます（Enter で `auto`：RAM 40 GiB 以下は `gyro-m`、それ以外は `ud-iq4-xs`）。スクリプトからは `download_model.bat --model {auto,ud-iq4-xs,iq3-s,gyro-m}`（既定は従来どおり `iq3-s`）または `python tools\prepare_model.py --list-models` を使います。

| `--model` | 取得元 | 構成 | 推奨 RAM / コンテキスト |
|---|---|---|---|
| `ud-iq4-xs` | `unsloth/Qwen3.8-Flash-Next-GGUF` | 4 シャード（`data\models\ud_iq4_xs\`） | 64 GB / 252K（最高品質） |
| `iq3-s` | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` | 2 シャード（`data\models\`、推奨空き容量約 140 GB） | 64 GB / 252K（高速・コンパクト） |
| `gyro-m` | `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF` | 単一 GGUF（`data\models\gyro_m_tq2_0\`） | 32 GB（`ArcHitecture-L`）/ 128K |

Vision 用 `mmproj` は 3 モデルで共有され、複数モデルを用意しても取得は 1 回だけです。起動後は `http://127.0.0.1:8080/v1` に OpenAI 互換クライアントから接続できます。

## ArcHitecture-H（汎用 x86-64-v3 ＋ Arc Pro B70 / B65）

既定ビルド（`generic-x86_64-v3`、`build.bat`）は AVX-512 を前提にしません。AVX-512 を持たない Intel Core Ultra などの x86-64-v3 CPU で動作し、AVX-512 / AVX-VNNI / AVX2 のカーネルを実行時に CPUID で自動選択します。Zen 5 向けネイティブビルドは `build.bat --preset zen5-b70-native` で引き続き使えます。Intel Arc Pro B65（32 GB）は動的プローブ経路による互換設計済みで、実機での検証はまだありません。**実機テストにご協力いただける方を募集しています。** 詳細は [docs/BUILD.md](docs/BUILD.md)（英語）を参照してください。

## ArcHitecture-L（32 GB RAM 省 DRAM プロファイル）

同一バイナリのまま、**32 GB RAM**（**Windows ページファイル 32 GB 以上**＝総コミット上限 56 GiB 以上が前提）＋ Intel Arc Pro B70 / B65（32 GB）環境での動作に対応しています。推奨モデルは **Gyro-M**（`TQ2_T`＋Hadamard 回転＋51B Engram `Q8_0`、`experts.bin` 29.88 GiB）です。

- **自動検出と GUI ランチャー**：起動時の物理 RAM が `<= 40 GiB` の場合、エンジンが自動的に `memory profile=low-ram-32g`（`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`；環境変数 `ARCHI_LOW_RAM_PROFILE=0|1` や `ARCHI_ARENA_PIN_BUDGET_GIB` で上書き可）を適用します。GUI ランチャー（`architec-launcher.exe`）は **既定 128K コンテキスト**（`--max-context 131072`）・`--conversation-cache-mib 512` を自動適用し、Gyro-M パックも自動認識します。
- **32 GB バルーン模擬実測結果（Gyro-M、128K 既定／252K）**：
  - **128K 既定（検証 3 構成すべて PASS）**：既定の `pin=0.0 GiB`（`pin0-c512`, `conv-cache=512 MiB`）で 4K デコード床 **80.36 tok/s**、83K デコード床 **74.01 tok/s**（64 GB 本線比 **90.5%**）、83K TTFT 床 **40.97 s**、最小空き物理 RAM **2.62 GiB**、仮想 32 GB コミット **40.71 GiB**、WDDM Shared GPU ピーク **2.12 GiB**、最小空き VRAM **980 MiB**（`18,966` スロット常駐）、`smoke 5/5`（5.67 s）、緊急解放・クラッシュ **0 件**を達成しました（`pin=1.0 GiB` でも最小空き RAM 2.00 GiB・70.57 tok/s で PASS）。
  - **252K（設定可・32 GB 環境では実験的）**：227K トークン単発入力はデコード **69.97〜71.63 tok/s**（TTFT 83.8〜85.0 s、キャッシュヒット率 100%）で応答し、4.1 GiB の会話スナップショットも RAM ゲートにより安全にディスク退避されました。一方で `pin=1.0` 条件下では物理 RAM 空きが **1.29 GiB** まで低下（125.2 s 時点で安全解放発動）し大量ページフォルト（`6.52M`）が発生します。**32 GB RAM 環境では 128K を既定とし、252K を継続利用する場合は 64 GB RAM を推奨します。**

## 対象ハードウェアと動作要件

| 項目 | 要件 |
|---|---|
| CPU | 汎用 x86-64-v3 CPU（AVX2 ＋ FMA ＋ F16C。`ArcHitecture-H` の既定ビルド。AMD Zen 5 の AVX-512 / VNNI / VBMI や AVX-VNNI は実行時に自動選択）。Zen 5 専用プリセット `build.bat --preset zen5-b70-native` も並存 |
| RAM | **64 GB 推奨**（252K コンテキスト、`UD-IQ4_XS` / `IQ3_S`、測定は DDR5-5600 で実施）。**32 GB** は `ArcHitecture-L` で対応（**Windows ページファイル 32 GB 以上必須**、`Gyro-M`・**既定 128K**） |
| GPU | Intel Arc Pro B70、32 GB、Xe2（実測済み）。Intel Arc Pro B65、32 GB は互換設計済み（実機テスト協力を募集中） |
| OS | Windows 11 24H2 |
| ツールチェーン（ビルド時のみ） | Intel oneAPI 2026（`icx`）、CMake、Ninja |
| Python | 3.11 以上（serve 層とモデル用ツール） |

上記以外のハードウェア（x86-64-v3 未満の CPU、Intel Arc Pro B70 / B65 以外の GPU）は対象外です。

## アーキテクチャ概要

- `own/`: 自作の SYCL/Xe2 GPU カーネル、x86-64-v3 / Zen 5 CPU カーネル、HostArenaPager、低 RAM 自動プロファイル、ExpertCache、prefill/decode ランタイム、投機的デコード、Language Guard、Runtime Control Vector、純 Win32 GUI ランチャー（`own/launcher/`）、GGUF リーダ/逆量子化、Python 製の `:8080` サーバ（`own/serve/`）。
- `include/archi/`: 公開する `archi::` の型とインターフェースの宣言。
- `engine/`: `archi::` のインターフェースを `own/` に結びつける C++/SYCL の翻訳単位。
- `tests/`: 自己完結のホスト、CPU、ランチャー、B70 GPU 向けテストスイート。
- `tools/`: 監査スクリプト（`audit_zero_deps.py`, `audit_avx512_isa.py`）、モデル準備スクリプト（`build_pack.py`, `prepare_model.py`）、リリース梱包スクリプト。
- `ACZ1` コーデック（`own/runtime/conv_disk_codec_b70.hpp`）: ツリー内に持つ会話フォルダ用コーデック（バイトシャッフル＋LZ4 風ブロックコーダ）。
- `architec-vision`: 純 CPU の vision ランナー。GPU や SYCL には依存しません。

## 実測ベンチマーク（Verified Benchmarks）

測定環境: Windows 11 24H2、AMD Zen 5（16C/32T）、Intel Arc Pro B70 32 GB、64 GB DDR5-5600、Intel oneAPI 2026 `icx` ＋ Ninja（`generic-x86_64-v3` 単一バイナリ）。

**バイナリ（v1.3.0；リリースビルド実測検証済み）**

| 項目 | `architec.exe` | `architec-vision.exe` | `architec-launcher.exe` |
|---|---|---|---|
| バージョン | `architec-core-1.3.0` | `architec-vision-core-1.3.0` | `architec-launcher-1.3.0` |
| サイズ | 約 28.52 MiB（29,903,360 B） | 約 298.0 KiB（305,152 B） | 約 0.777 MiB（814,592 B） |
| クリーンビルド | 約 91.77 s（オフライン） | 約 3.7 s | 約 5.3 s |
| その他 | SPIR-V 92 個、92/92 有効（`ContractionOff` 13/275）、同梱 DLL 0 | 3 ISA 自動選択、起動 48.7 ms、待機 Private 7.3 MiB、GPU DLL 0 | 純 C++20＋Win32、待機 Private 約 2.7 MiB、外部/GPU DLL 0 |

**テキスト推論（64 GB RAM、投機ウィンドウ `spec=4`、`kv=int8`、R3/R2 既定 OFF）**

| 指標 | `UD-IQ4_XS`（32K / 252K） | `IQ3_S`（32K / 252K） |
|---|---|---|
| コールド prefill | 13.77 s / 86.48 s | 12.85 s / 83.19 s |
| デコード（床 / E2E） | 81.8 tok/s / 76.8 tok/s（稼働サーバ確認 約 85〜95 tok/s） | 82.3 tok/s / 77〜80 tok/s（稼働サーバ確認 約 103 tok/s） |
| 常駐 expert スロット / 空き VRAM | 9,330 / 約 1,101 MiB | 11,513〜11,520 / 約 1,030 MiB |
| 自作カーネルの GPU 占有率（`R_all`） | 97.0% / 98.3% | 97.0% / 98.4% |

その他: ウォーム起動は約 4.2〜4.7 s、Private RAM のピークは約 36.0〜37.0 GiB です。

テスト: 非 AVX-512 x86-64-v3 実機で CTest 36/36 PASS（既定 AVX-VNNI・強制 AVX2 とも）、および Desktop Zen 5 / B70 GPU フルスイート全 PASS（`archi_zero_deps_test` 5,492/5,492、`archi_cvec_test` 844/844、`archi_vision_test` 775/775、`archi_h_dispatch_test` 579/579、`archi_launcher_test` 475/475、`archi_core_test` 406/406、`archi_lang_guard_test` 138/138）。

## ライセンス

二層構成です（[LICENSE](LICENSE) を参照）。

- **レイヤー 1: エンジン全体（`architec.exe`）**: `LGPL-3.0-or-later`。GNU GPL version 3 の Section 7 追加許諾（Intel oneAPI、Windows UCRT、MSVC ランタイムライブラリとのリンク）つきです。全文: [LGPL-3.0](COPYING.LESSER)、[GPL-3.0](COPYING)。
- **レイヤー 2: 独立して自作したコンポーネント**（`architec-vision`、`architec-launcher`、`own/serve/`、`tools/`、`ACZ1` コーデック、CPU traits、`.bat` ランチャー、設定例）: `MIT`（[own/LICENSE](own/LICENSE)）。

## 由来と謝辞（Acknowledgments & Origin）

ArcHitecture-core は、次の 2 つの上流プロジェクトの成果の上に成り立っています。作者の皆様に感謝します。

- **Strata**（MIT、Copyright (c) 2026 Niko1221 and the Strata contributors）
- **XeStrata**（LGPL-3.0-or-later ＋ GPLv3 Section 7 追加許諾、Copyright (C) 2026 MistVVK and the XeStrata contributors。Strata の移植）

本プロジェクトはこれらを Windows 11 24H2 ＋ Intel Arc Pro B70 / B65（32 GB）向けに再構成し、大半のコンポーネントを独自実装に置き換えています。外部ライブラリのリンクは 0、同梱する外部 DLL も 0 です。ggml 由来の内容は、仕様で固定された定数表とブロックレイアウトだけで、`own/kernels/iq_ggml_grids_mit.hpp`（MIT、Copyright (c) 2023-2026 The ggml authors、実装ロジックは 0 行）に隔離しています。詳細は [NOTICE](NOTICE) と [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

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
