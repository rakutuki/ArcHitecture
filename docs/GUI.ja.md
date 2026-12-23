<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture Launcher — GUI 説明書（v1.18.0）

[English](GUI.md) | **日本語**

`architec-launcher.exe` は、**ArcHitecture-core v1.18.0** 専用の純 C++20 ＋ Win32 製 GUI ランチャーです（`MIT` ライセンス・外部 DLL 0・GPU DLL 0・`static_dxgi == False`・約 1.46 MiB）。バッチスクリプト（`setup.bat`, `build.bat`, `download_model.bat`, `start.bat`）と完全共存でき、起動時ハードウェア診断（DXGI `Shared GPU Cap` ＆ 258V 32 GB UMA デュアル主力案内含む）・2 階層プロファイル管理（全 7 初期プロファイル保護＋個人設定）・`ArcHitecture-X` 4 段階 Speed Mode＆4 ステップ導入ガイド・`ArcHitecture-MG` 4 段階動作プロファイル＆UMA `GSQ-RCO-IQ3_XXS` 自動優先・オフラインビルド・モデル選択導入・サーバー起動/安全停止・ランタイム制御・全系統 Control Vector ワンクリック自己校正・リアルタイムログ・保存済み会話管理を 1 つのネイティブ画面から操作できます。

## 1. 起動方法と基本動作

- **ビルド済みバイナリ ZIP 利用時**：`bin\architec-launcher.exe`（またはルート配置の `ArcHitecture-Launcher.exe`）をダブルクリックして起動します。
- **ソースビルド時**：`build.bat` 実行後、`build\architec-launcher.exe` を起動します。
- **ライト／ダーク切替**：画面右上の切替ボタン（`☀ ライト` / `☾ ダーク`）で即時切替でき、Windows ダークタイトルバーにも自動追従します。
- **実行中の設定ロック**：サーバー稼働中・ビルド実行中・モデル導入中・Control Vector 自動生成中は設定変更が自動ロックされ、不整合を防止します。

## 2. タブ別の操作ガイド

画面は上部のステータス／ライブメトリクスバーと、4 つのタブ（**メイン**・**詳細設定**・**環境・ビルド**・**会話**）で構成されます。

### 2.1 上部ステータスバー ＆ 基本操作

- **状態表示**：`停止中` / `起動中` / `稼働中`（`/health` と `/metrics` から空き VRAM・エキスパートスロット数・稼働時間・エンジンバージョンを自動表示）/ `ビルド実行中` / `モデル導入中` / `Control Vector 自動生成中` を表示します。
- **`▶ サーバー起動`**：ポート空き状況・モデルファイル実在・Control Vector GGUF 次元/層範囲・Adaptive Loop アダプタ有無を事前検証し、Windows Job Object 配下で `own/serve/server.py` と選択エンジン（`architec.exe` / `architec-q4.exe` / `architec-ds4.exe` / `architec-m5.exe` / `architec-mg.exe`）を起動します。プロファイル切替時（特に `H → X` / `H → M5` / `H → MG`）は、旧プロファイル専用の会話キャッシュ・CLI フラグを自動浄化して対象エンジンの既定値を安全復元します。`ArcHitecture-M5` で初回 `--pack-cache` を有効にした場合は自動で待機タイムアウトを拡張します（初回約 `150 秒`、2 回目以降 `15〜16 秒`）。
- **`■ 停止`**：Named Event（`ARCHI_SHUTDOWN_EVENT`）によるグレースフル終了を行い、学習済みエキスパートプロファイルや会話キャッシュを安全に保存したうえで子プロセス鎖を確実に終了します。
- **`API URL コピー`**：`http://<Bind IP>:<ポート>/v1` をワンクリックでクリップボードへコピーします。

### 2.2 `メイン` タブ

1. **起動時ハードウェア規模簡易診断 ＆ 258V デュアル主力案内**：
   - 純 Win32 と動的ロード DXGI（`LoadLibraryW("dxgi.dll")`, PE Import の GPU DLL 0）および `IOCTL_STORAGE_GET_DEVICE_NUMBER` / `IOCTL_STORAGE_QUERY_PROPERTY` により、CPU ISA・専用 VRAM／iGPU UMA・**DXGI `Shared GPU Cap`**（例：`24.0 GiB (All-Resident Ready)` vs 既定 `15.8 GiB (Default 50%)`）・物理 RAM／OS コミット上限・ストレージの物理ディスク番号とバス種別（`NVMe` / `SATA` / `USB`）を診断し、`logs/hardware-diagnosis.json` へ自動出力します。
   - **32 GB UMA（Core Ultra 7 258V / Arc 140V 等）でのデュアル主力ガイド**：共有上限 24 GB 拡張機では **`S`（高速テキスト・全常駐 `exec_res_` `22.5 tok/s`）** と **`MG`（`GSQ-RCO-IQ3_XXS` マルチモーダル Vision＋30B Dense `17.8 tok/s`）** のデュアル主力運用を自動案内します。18 GB 既定枠（`< 22.0 GiB`）で大容量 MG モデルや全常駐想定を選択した場合は非ブロッキングの助言警告を表示します。
   - RAM/VRAM 不足・SATA 接続・同一物理 SSD 上の別パーティションミラー・ページファイル不足を検出すると警告バナーと推奨プロファイルを表示し、起動ボタン押下時にも確認ダイアログを出します。
2. **2 階層プロファイル ＆ 基本設定**：
   - **初期プロファイル 7 種（上書き保護ロック付き）**：
     - **`X`**: `ArcHitecture-X`（DeepSeek-V4.1 748B / Dual-NVMe / 64GB+32GB）
     - **`H`**: `ArcHitecture-H`（Qwen3.8 `UD-IQ4_XS` 高精度 / 64GB+32GB）
     - **`N`**: `ArcHitecture-N`（Qwen3.8 `GSQ-RCO-IQ3_S` 標準 / 64GB+32GB）
     - **`M5`**: `ArcHitecture-M5`（Mistral 5 Nano `MXFP4` / 省 RAM 13–26GB / 64GB+32GB）
     - **`L`**: `ArcHitecture-L`（Qwen3.8 `Gyro-M TQ2_0` / 32GB RAM 特化）
     - **`S`**: `ArcHitecture-S`（Qwen4-35B-A3B 省 VRAM / iGPU UMA 対応）
     - **`MG`**: **`ArcHitecture-MG`（Muse Glimmer 1.5 30B + ViT-G/14 / 32GB VRAM・UMA 対応）** — 32 GB UMA 環境では自動的に `GSQ-RCO-IQ3_XXS` を最優先選択し、コンテキスト既定値を 18 GB 既定枠では **`16384`**、24 GB 拡張枠および dGPU では **`32768`** へ自動最適化します（DFlash フォールバックも実ファイル名 `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` に整合）。
   - **個人プロファイル（`config/profiles/<name>.json`）**：個別調整後に「新規保存...」「上書き保存」「削除」が可能（初期 7 種および本番 `prod-architec-*.json` は厳格に上書き保護、全 `*.example.json` は低優先サンプル扱い）。
   - **`ArcHitecture-X` 4 ステップ導入ガイド ＆ 4 段階 Speed Mode**：本体 NVMe #1・別物理 NVMe #2 ミラー＆バイト一致・DSpark/Tokenizer/Vision・RAM/ページファイルを信号機ステータスで点検し、`Lossless (Top-6)`（既定）・`Smart Hybrid`・`Turbo 20+ (Top-5)`・`Max Speed (Top-4)` を選択可能。
   - **モデル連動同期**：モデル切替時に対象エンジン（全 5 エンジン）・Vision ランナー（`MG` は内蔵 `mmproj`、`M5` はテキスト専用 `images: false`）・既定コンテキスト長・`keepwarm`・Control Vector 仕様（`H/L: 2560d` / `F/F-loop/S: 2048d` / `X: 5120d` / `M5: 3072d` v4 / `MG: 6656d` Dual-Mode）が自動連動します。
   - **既定温度 ＆ 思考モード / 動作プロファイル**：`M5` 選択時は 3 段階動作プロファイル（`standard` / `creative` / `reasoning`）と Reasoning Effort（`none` 即答 `0.26 s`〜`max`）、`MG` 選択時は 4 段階動作プロファイル（`strict_guard` / `standard` / `coding_agent` / `creative`）へ自動切替されます。
3. **ランタイム制御 ＆ リアルタイムログ**：
   - **日本語出力ガード**：ワンクリック ON/OFF（Qwen4 で ON にすると `top_nsigma=1.2`・`relax_consecutive_hits=0` 自動連動；`M5`・`MG`・`X` は既定 OFF）。
   - **リアルタイムログ**：`定期チェック(keepwarm)ログを除外`・`自動スクロール`・`ログ保存`・`クリア` に対応。

### 2.3 `詳細設定` タブ

1. **モデル格納フォルダ・設定プロファイル管理**：既定モデルルート変更、単発パック参照、既存 JSON 読込、ユーザー設定保存／別名保存。
2. **日本語出力ガード詳細 ＆ 機密エフェメラルモード（`--ephemeral`）**：`auto`（Language Guard v2 推奨・誤解除 `0/30`・Think-Lite `0.5x`・外国語自動解除 `27/27`）／`ja`／`ja-hard` と、ゼロディスク実行 `--ephemeral` を切替可能。
3. **Control Vector ステアリング（既定 OFF・全系統ワンクリック自己校正対応）**：
   - モデル重み・ベクトルは同梱せず、利用者用意の `.gguf` または **内蔵ワンクリック自己校正（完全オフライン）** で生成した `.gguf` を利用します。
   - **全 5 エンジン対応の自動ルーティング**：
     - `Qwen3.8`（`2560d`）・`Qwen4`（`2048d`）：Dual-Mode Rank-2 校正（`calibrate_cvec.py`）
     - **`ArcHitecture-X`（`5120d` `mHC`）**：`--model-family ds4`・`--no-l1-dynamic-promote`・`--no-dspark` 自動配線で B70 上での 64 ペア／40 アンカー E2E 自己校正をワンクリック完遂
     - **`ArcHitecture-M5`（`3072d` v4）**：既定 `over_refusal` / `composite` 選択のみで `per-block-v4`・Rank-5・`B08..B36` `branch_writes`・Pass-2 On-Policy 洗練へ自動連動（0%→100% 単調進捗表示）
     - **`ArcHitecture-MG`（`6656d` Dual-Mode）**：専用 `tools/calibrate_mg_cvec.py` へ自動ルーティングし、埋め込み `cvec.*` メタデータ（`mode`, `preset`, `layer_start/end`, `recommended_scale`）を自動同期
   - **UMA / dGPU 自動最適化 ＆ 安全ロック**：iGPU UMA 環境では省メモリ・短時間プロファイル（最小空き RAM `>= 3.00 GiB`）を自動適用し、サーバー稼働中・ポート占有時の二重起動を防止します。
4. **Adaptive Looped（Qwen4 専用・既定 OFF）**：`loop_sidecar.safetensors` 指定と `auto` / `fixed (T=3/2)` モード選択・事前整合検証。

### 2.4 `環境・ビルド` タブ

1. **環境診断・解決パス一覧**：全 5 推論エンジン＋Vision ランナー・`.venv`・設定ファイル・物理 RAM・コミット上限・CPU ISA・DXGI `Shared GPU Cap` ＆ iGPU UMA 状態（GPU DLL 依存 0 件）・管理者権限を一覧表示。Core Ultra 200V（Arc 140V 32 GB UMA）では `S`（`arc-140v-uma-32gb`）＋ `MG`（`IQ3_XXS`）のデュアル主力構成を案内します。
2. **モデル選択導入（`tools/prepare_model.py` 連携）**：進捗バー付きダウンロード（レジューム対応）・パック変換・`mmproj` 変換・設定生成を一括実行。
3. **ツールチェーン診断・オフラインビルド**：Intel oneAPI `icx`・`cmake`・`ninja` を検出し、`generic-x86_64-v3`（既定）または `zen5-b70-native` でオフラインビルドを実行。

### 2.5 `会話` タブ

- 稼働中サーバーの `GET /v1/conversations` から保存済み会話セッション一覧（物理パス非露出）を取得・更新・確認付き削除（`DELETE /v1/conversations/<id>`）できます。

## 3. ランチャーのコマンドライン引数（自動化・自己診断）

| フラグ | 機能 |
|---|---|
| `--version` | バージョン（`architec-launcher-1.3.0`）を表示して終了 |
| `--selftest` | ランチャー内蔵の自己テストを実行（終了コード `0` = 合格） |
| `--check-env` | 環境診断・解決パスを出力して終了 |
| `--root <dir>` / `--config <path>` | ルートディレクトリまたは初期読込 JSON 設定ファイルを指定 |
| `--headless-build --preset <name> [--build-dir <dir>]` | GUI を開かずオフラインビルドを実行 |
| `--headless-run [--ready-timeout-s N] [--hold-ms N]` | GUI なしでサーバーを起動し `/health` 待機後、指定時間保持して正常終了 |
| `--gui-smoke-ms <ms>` | GUI ウィンドウを起動し `<ms>` ミリ秒後に自動終了（UI スモークテスト用） |
| `--pack`, `--engine`, `--host`, `--port`, `--max-context`, `--memory-profile`, `--lang-guard`, `--cvec-*` | 起動パラメータおよびランタイム制御を CLI から上書き |

## 4. トラブルシューティング

- **「ポート使用中」エラー**：別プロセスが `:8080` を占有しています。既存サーバーを停止するかポートを変更してください。
- **258V / 32 GB UMA で `Shared GPU Cap: 15.8 GiB (Default 50%)` と表示される場合**：既定 18 GB 枠でも `ArcHitecture-S`（4 層 RAM 安全ガード部分常駐）と `ArcHitecture-MG`（`GSQ-RCO-IQ3_XXS`・既定 16K）が安全に動作します。Intel グラフィックスセンターで共有 GPU メモリ上限を **24 GB** へ拡張すると、手動環境変数ゼロで `S` 全常駐（`exec_res_`）と `MG` 32K が自動有効化されます。
- **32 GB RAM でのページファイル警告**：`ArcHitecture-L`（`Gyro-M`）利用時は Windows ページファイルを 32 GB 以上に設定するか、`ArcHitecture-F` / `S` / `MG` をご利用ください。
- **Control Vector 検証エラー**：GGUF の次元数（Qwen3.8: `2560`, Qwen4: `2048`, `X`: `5120`, `M5`: `3072`, `MG`: `6656`）と層範囲が対象モデルと一致しているか確認してください。

関連ドキュメント：[CLI 説明書・コマンドリスト](CLI.ja.md) | [ビルド手順](BUILD.ja.md) | [ベンチマーク結果](BENCHMARKS.ja.md) | [アーキテクチャ・技術詳細](ARCHITECTURE.ja.md)
