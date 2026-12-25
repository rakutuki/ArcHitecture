<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — CLI 説明書・コマンドリスト（v1.20.0）

[English](CLI.md) | **日本語**

本ドキュメントは **ArcHitecture-core v1.20.0** の全 CLI エントリポイント、バッチスクリプト、規範サンプル設定（`config/*.example.json`）、API サーバー引数、全 5 推論エンジンオプション（`architec.exe`・`architec-q4.exe`・`architec-ds4.exe`・`architec-m5.exe`・`architec-mg.exe`）、Vision ランナー、GUI ランチャー、補助ツール、HTTP API エンドポイント（OpenAI `role: "developer"` および `ArcHitecture-X` インライン思考予算制御含む）、および環境変数／Kill-Switch の一覧です。


## 1. ルート・バッチスクリプト ＆ 規範サンプル設定（Windows）

リポジトリルート、または展開済みバイナリ ZIP のルートから実行します：

| コマンド | 機能と主なフラグ |
|---|---|
| `setup.bat` | ワンストップ導入ウィザード（環境診断・`.venv` 作成・`bin\architec.exe` 不在時のオフラインビルド・モデル導入）。フラグ：`--check-only`, `--skip-build`, `--skip-model`, `--yes` |
| `build.bat` | Intel oneAPI `icx` ＋ Ninja ＋ CMake によるオフラインビルド。フラグ：`--preset generic-x86_64-v3`（既定）\| `--preset zen5-b70-native`, `--test`, `--no-test` |
| `download_model.bat` | 対話型モデルダウンローダ＆パック変換（`tools\prepare_model.py` ラッパー）。引数なしでモデル一覧を表示（Enter = `auto`）。引数指定時はそのまま転送（例：`download_model.bat --model qwen4-35b-a3b`） |
| `start.bat` | `.venv` と oneAPI を有効化し、`ZES_ENABLE_SYSMAN=1` を設定して `own\serve\server.py --engine architec --config config\architec.json --port 8080` を起動 |

**規範サンプル設定テンプレート（`config/*.example.json`、相対パス統一）**:
- `config/architec.example.json`: Desktop B70 `ArcHitecture-H` / `N`（397B, `--mtp-adaptive-window auto`）
- `config/architec-x.example.json`: Desktop B70 `ArcHitecture-X`（DeepSeek-V4.1 748B Dual-NVMe, `--dspark-experts-tier auto`, `--dspark-tree-gear-policy dynamic`）
- `config/architec-m5.example.json`: Desktop B70 `ArcHitecture-M5`（Mistral 5 Nano 95B-A7B, `--m5-gear-policy dynamic`, `--eviction-guard`）
- `config/architec-mg.example.json`: Desktop B70 `ArcHitecture-MG`（Muse Glimmer 1.5 30B `UD-Q4_K_XL` + ViT-G/14 Vision + DFlash-2 `Q4_K`, `prefill_chunk=1024`）
- `config/architec-258v-s-24gb.example.json`: 258V 24 GB UMA `ArcHitecture-S`（`Qwen4-35B-A3B UD-IQ4_XS`, **`env: {}` 手動環境変数ゼロ全常駐**）
- `config/architec-258v-mg-iq3xxs.example.json`: 258V 32 GB UMA `ArcHitecture-MG`（`GSQ-RCO-IQ3_XXS` + オンデマンド Vision + DFlash-2 `Q4_K`, `prefill_chunk=512`）


## 2. OpenAI 互換 API サーバー（`own/serve/server.py`）

```bat
python own\serve\server.py --engine architec --config config\architec.json --port 8080
```

| フラグ | 既定値 / 選択肢 | 説明 |
|---|---|---|
| `--engine` | `architec` | エンジン種別（`config["exe"]`・`config["protocol"]` に応じて全 5 エンジン `architec.exe` / `architec-q4.exe` / `architec-ds4.exe` / `architec-m5.exe` / `architec-mg.exe` を統一制御） |
| `--config <path>` | — | サーバー設定 JSON のパス（例：`config\architec.json`） |
| `--host <ip>` | `127.0.0.1` | バインド IP（`0.0.0.0` で LAN 公開する場合は必ず `ARCHI_API_KEY` を設定） |
| `--port <port>` | `8080` | 待受 TCP ポート |
| `--api-key <key>` | *(無効)* | `Authorization: Bearer <key>` または `X-API-Key: <key>` 認証を有効化（`ARCHI_API_KEY` でも指定可） |
| `--tokenizer <dir>` | *(設定ファイル値)* | トークナイザディレクトリを上書き指定（`ArcHitecture-MG` は GGUF 内蔵トークナイザを自動利用） |
| `--vision <path>` | *(設定ファイル値)* | 外部 Vision ランナー設定を上書き指定（`ArcHitecture-MG` は内蔵 `mmproj` を自動制御） |
| `--keepwarm-s <sec>` | `25` | アイドル時 keepwarm 間隔（秒）。Windows WDDM の約 60 秒 VRAM 退避を防止（`ArcHitecture-X` は既定 `0`） |
| `--lang-guard` | `off` \| `auto` \| `ja` \| `ja-soft` \| `ja-hard` | 動的日本語 Language Guard v2 モード（Qwen3.8 / X / M5 / MG は既定 `off`、Qwen4 は `prepare_model.py` で `auto`・`relax_consecutive_hits=0`・Think-Lite 既定有効；厳格遮断時は `ja-hard` を使用） |
| `--lang-guard-think` | *(フラグ)* | `<think>` ブロック内にもフル強度の Language Guard を適用（Qwen4 `auto` 既定では `<think>` 内は Think-Lite `0.5x` 静的異言語減算＋英数コード無制限） |
| `--top-nsigma <val>` | `-1.0`（OFF） | `architec-q4.exe` の既定 Top-$n\sigma$ 閾値（Qwen4 は `prepare_model.py` で既定 `1.2`；`ARCHI_TOP_NSIGMA=-1` で設定上書き無効化可） |
| `--default-reasoning-effort <lvl>` | `auto` \| `none` \| `low` \| `medium` \| `high` \| `max` | リクエスト省略時の既定 Reasoning Effort（`ArcHitecture-M5` で `none` 指定時は約 `0.26 s` 即答、`ArcHitecture-MG` は既定 `medium`） |
| `--max-think-frac <f>` | `0.75`（M5） | `max_tokens` に対する `<think>` の上限比率（`architec-m5.exe` / サーバー共通） |
| `--ephemeral` / `--no-ephemeral` | *(無効)* | ゼロディスク機密モード（ログ・会話・プロファイル等のディスク書込 `0 B`＋終了時 `SecureZeroMemory` 消去） |
| `--cvec-enabled` | `off` \| `on` | Runtime Control Vector の有効化（既定 `off`） |
| `--cvec-preset` | `auto` \| `off` | `--cvec-path` 未指定で有効化時に `models\control_vectors\` から一致する `.gguf`（`2560d` / `2048d` / `5120d` / `3072d` / `6656d`）を自動選択し、埋め込み推奨スケール・有効層範囲を自動連動 |
| `--cvec-path <gguf>` | — | 利用者用意または自己校正生成の Control Vector `.gguf` パス |
| `--cvec-scale <f>` / `--cvec-scale2 <f>` | `1.0` *(または埋め込み推奨値)* | 既定の適用強度（リクエストごとに `cvec_scale` / `cvec_scale2` で連続上書き可；`scale2` 省略時は連動） |
| `--cvec-mode` / `--cvec-dir` / `--cvec-layers <a-b>` | `project` / `per-layer` / 埋め込み層範囲 | 直交射影（`project`）または加算（`add`）、層方向、適用層範囲の明示指定 |
| `--conversation-save <dir>` | *(設定ファイル値)* | 会話 KV スナップショット保存先（`--conversation-save-compress` で `ACZ1` 圧縮） |
| `--expert-profile <file>` / `--expert-profile-save <file>` | *(設定ファイル値)* | 学習済み MoE エキスパートプロファイルの読込／自動保存（`--expert-profile-save-every N`） |


## 3. 推論エンジン本体（全 5 エンジン CLI）

### 3.1 `architec.exe` ＆ `architec-q4.exe` 共通主要オプション

| 分類 | フラグ | 説明 |
|---|---|---|
| **情報・動作モード** | `--version`, `--help`, `--serve` | バージョン／ヘルプ表示、または JSON-line IPC サーブモード起動（`server.py` から使用） |
| **モデル指定** | `--pack <dir>`, `--native <gguf>`, `--ple-gguf <gguf>`, `--mtp <dir\|auto\|off>` | エキスパートパック・本体 GGUF Shard 1・PLE/Engram GGUF・MTP ドラフトヘッド（`architec-q4.exe` の `auto` は内蔵 `blk.40 Q5_K` を Direct-I/O 直読） |
| **コンテキスト・KV** | `--max-context <N>`, `--kv <int8\|q4\|bf16>`, `--kv-grow`, `--no-kv-grow` | 最大コンテキスト長（`32768` / `65536` / `131072` / `262144` 等）および KV キャッシュ量子化 |
| **VRAM・キャッシュ** | `--expert-cache <auto\|N>`, `--expert-profile <file>`, `--expert-profile-save <file>`, `--pcie-frac <f>`, `--prefill <auto\|...>` | 常駐エキスパート枠数（`auto` は空き VRAM または DXGI 共有上限を動的プローブ）・学習プロファイル・PCIe 配分・Prefill 方式 |
| **投機デコード・適応窓** | `--spec <N>`, `--spec-min-p <f>`, `--mtp-adaptive-window <auto\|on\|off\|b70>`, `--suffix-draft <N>`, `--lookup-chain <N>`, `--mtp-hnorm <pooled\|...>` | 投機窓サイズおよび **3 プロファイル常駐度連動適応窓ヒステリシス**（`auto` 既定：`H` では `partial_resident_cold`、`F` では `dgpu_all_resident`、`S` 24GB 全常駐では `uma_all_resident` を自動選択；`off` で無効化） |
| **サンプリング** | `--temperature <f>`, `--top-p <f>`, `--top-k <N>`, `--greedy`, `--seed <N>`, `--max-new <N>` | CLI 直接推論（`--tokens` / `--tokens-file`）時のサンプリング制御 |
| **会話キャッシュ** | `--conversation-cache-mib <M>`, `--conversation-cache-min-free-mib <M>`, `--conversation-save <dir>`, `--conversation-save-compress`, `--prompt-cache-tail`, `--prompt-cache-spread` | RAM 内およびディスク（`ACZ1` 圧縮）会話 KV チェックポイント制御 |
| **Control Vector** | `--control-vector <gguf>`, `--control-vector-scaled <gguf:scale>`, `--control-vector-layer-range <A> <B>`, `--cvec-scale2 <f32>`, `--cvec-mode <project\|add>`, `--cvec-dir <per-layer\|shared\|single:L>`, `--cvec-tap-in <acvi>`, `--cvec-tap-out <acvt>` | ランタイム Control Vector（v2 / v4 Rank-1..6 `branch_writes` 対応；未指定時追加 VRAM `0 B`）および自己校正用バッチ残差タップ |
| **安全保護・Vision・診断** | `--eviction-guard` / `--no-eviction-guard`, `--vision`, `--stats`, `--stage-timing`, `--hw-bench`, `--kernel-bench`, `--no-capture` | B70 アイドル VRAM 退避防衛（`EvictionGuard`）、マルチモーダル入力、計測・プロファイリング用フラグ |

### 3.2 `architec-q4.exe` 専用オプション（`ArcHitecture-F` / `F-loop` / `S`）

| フラグ | 既定値 / 選択肢 | 説明 |
|---|---|---|
| `--ple-io <direct\|mmap>` | `direct` | 単独または同梱 Engram PLE テーブルに対する非バッファ SSD 直接読込 |
| `--vram-budget-mib <M>` | *(自動)* | 連続 VRAM 上限（MiB）。例：10 GB Arc B570 向け `9728`、12 GB Arc B580 向け `11776` |
| `--batch <auto\|0\|1..8>` | `auto` | マルチスロット並列実行（`0` は 1 スロット逐次強制、`auto` は B70 で 64K 4 並列・128K 3 並列を自動承認） |
| `--batch-mtp` / `--no-batch-mtp` | 有効 | マルチスロット並列時の内蔵 MTP 有効／無効切替 |
| `--draft-vocab <path\|off>` | *(dGPU 既定 off / UMA は `32K` 推奨)* | 頻度校正 MTP ドラフト語彙サブセット（`tools/make_draft_vocab.py` で生成） |
| `--top-nsigma <val>` | `-1.0`（OFF） | 生ロジット標準偏差に基づく Top-$n\sigma$ 切り捨て（高温 `T=1.0` 思考＋`--lang-guard auto` 時は `1.2` 推奨） |
| `--loop-adapter <path>` | *(なし)* | `loop_sidecar.safetensors` を指定し `ArcHitecture-F-loop` を有効化 |
| `--loop-mode <off\|auto\|fixed>`, `--loop-passes <1\|2\|3>`, `--loop-cache-mode <commit_p1\|isolated>`, `--loop-prefill <same\|off>`, `--loop-tau-p1 <f>`, `--loop-tau-p2 <f>`, `--loopcd-omega <f>`, `--loopcd-ref <first\|prev>` | `auto` / `3` / `commit_p1` / `same` | Adaptive Looped Core 動作設定（`commit_p1` により 128K/252K でも KV 追加増分 `0 MiB`） |

### 3.3 `architec-mg.exe` 専用オプション（`ArcHitecture-MG`：`Meta Muse Glimmer 1.5` 30B Dense）

`architec-mg-1.16.4` は純 MIT GSQ-RCO 全 15 量子化型（`UD-Q4_K_XL`, `GSQ-RCO-IQ3_XXS`, `IQ2_S`, `Q6_K`, `Q8_0` 等）を自動認識し、258V 32 GB UMA 検出時は部分 `MapViewOfFile`（WorkingSet `11.79 GiB`）とオンデマンド Vision（解放後 VRAM `0 B`）を自動適用します。

| フラグ | 既定値 / 選択肢 | 説明 |
|---|---|---|
| `--model <gguf>` | *(必須)* | 本体 30B Dense GGUF パス（B70: `UD-Q4_K_XL.gguf`, 258V UMA: `GSQ-RCO-IQ3_XXS.gguf` 推奨） |
| `--mmproj <gguf>` | *(任意)* | 内蔵 50 層 `ViT-G/14` Vision プロジェクタ GGUF（B70: `BF16` 全常駐 / 258V UMA: `Q8_0` オンデマンド展開＆即時 VRAM `0 B` 解放） |
| `--dflash <gguf>` | *(任意)* | 5 層非因果 Block-Diffusion `DFlash-2` ドラフタ GGUF（例：`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`、`Q6_K` XMX 統合済） |
| `--draft-gear <auto\|off\|k4\|k7\|k15>` | `auto` | `DFlash-2` 投機デコード 4-Gear 制御（`auto` = 実測サイクル比ヒステリシス、`off` = `M=1` 単発、`k4`/`k7`/`k15` = 固定ドラフト幅） |
| `--max-context <N>` | `32768` *(UMA 18GB 枠推奨 `16384`)* | 最大コンテキスト長（39 Local SWA `W=2048` ＋ 13 Global NoPE） |
| `--prefill-chunk <N>` | `1024`（dGPU） / `512`（UMA 自動） | Zero-Scratch XMX Prefill チャンクサイズ（`128..1024`） |
| `--image-max-tokens <N>` | `4096` | Vision 画像トークン上限 |
| `--control-vector <gguf>`, `--cvec-mode <additive_rms\|project_orth>`, `--cvec-scale <f>`, `--cvec-layers <A> <B>` | *(OFF)* | `6656d` Dual-Mode Zero-Regraph Control Vector 注入（動的切替時 Graph 再録画 `0 回`） |
| `--eviction-guard` / `--no-eviction-guard`, `--serve`, `--selftest`, `--version` | ON | B70 VRAM 退避防衛、JSON-line サーブモード、自己テスト（`--selftest`） |


## 4. `ArcHitecture-X` / `ArcHitecture-M5` / Vision ランナー ＆ 補助 CLI バイナリ

| 実行ファイル | 主なフラグ | 用途 |
|---|---|---|
| `architec-ds4.exe` | `--serve`, `--pack-dir <dir>`, `--mirror-experts <file>`, `--engram-gguf <file>`, `--dspark-gguf <file>`, `--dspark-experts-tier <auto\|vram\|host>`（既定 `auto`）, `--dspark-host-staging <0\|1>`（既定 `1`）, `--dspark-tree-gear-policy <dynamic\|legacy>`, `--dspark-draft-temp-scale <auto\|float>`（既定 `auto`）, `--dense-bin <path>`, `--dense-index <path>`, `--dump-dspark-calib <bin>`, `--ds4-verify-fp32-r2 <0\|1>`（既定 `1`）, `--gear1-minitree <0\|1>`（既定 `0`）, `--max-think-tokens <N>`, `--max-think-frac <f>`, `--think-start-id <id>`, `--think-end-id <id>`, `--think-close-ids <csv>`, `--l2-gb <G>`, `--vram-reserve-gb <G>`, `--max-ctx <N>`, `--no-l1-dynamic-promote`, `--control-vector-scaled <gguf:scale>`, `--eviction-guard`, `--selftest` | 独立 3 階層 **`ArcHitecture-X`**（`DeepSeek-V4.1-Flash-1214` 748B、`architec-ds4-1.20.0`）推論エンジン（Phase XT-11 数学的無損失 `--dspark-draft-temp-scale auto`［IPC `SET_OPT draft_temp_scale=...` 対応］・フルネイティブ `Q4_K` カーネル＆非破壊 `--dense-bin`/`--dense-index` 上書き＋ Phase XT-10 Zero-VRAM-Steal DSpark Active-Only DMA Staging・Win32 Job Object Full-L2 ガード・`STRP v1` 自動探索 `learned → ja-v1 → init`・ゼロ誤差 FP32 `1-SG WG=16 RPerSg=2` ＆ Fused Gate+Up+SwiGLU・4-Gear コールド回復・再 Prefill ゼロ Inline Thinking Budget Close・`5120d` CVec・`EvictionGuard`） |
| `architec-ds4-vision.exe` | `--serve`, `--selftest`, `--mmproj <gguf>`, `--model <gguf>`, `--threads <N>` | `ArcHitecture-X` 専用純 CPU `DeepSeek-ViT` マルチモーダル画像エンコーダ（常駐 VRAM `0 B`） |
| `architec-ds4-quant.exe` | `--help`, `--selftest`, `--src-type <Q6_K\|Q5_K\|Q8_0\|F32\|BF16>`, `--dst-type <Q4_K>`, `--calib-dspark-head` | `ArcHitecture-X` 専用純 CPU 高 SNR `Q4_K` 量子化器・DSpark 出力段自己蒸留ソルバ＆変換補助ツール（`architec-ds4-quant-1.20.0`, GPU DLL `0`） |
| `architec-m5.exe` | `--serve`, `--model <gguf>`, `--max-context <N>`（`32768`）, `--trunk-precision <fp8\|bf16>`, `--vram-min-free-mib <M>`（`1250`）, `--prefill-chunk <N>`（`512`）, `--m5-gear-policy <dynamic\|legacy>`（既定 `dynamic`）, `--eviction-guard` / `--no-eviction-guard`, `--pack-cache <path>`, `--expert-profile <json>`, `--dump-expert-freq <json>`, `--max-think-frac <f>`（`0.75`）, `--no-graph`, `--control-vector-scaled <gguf:scale>`, `--selftest` | 独立 MIT **`ArcHitecture-M5`**（`Mistral 5 Nano Preview` 95B-A7B `MXFP4`・テキスト専用、`architec-m5-1.17.0`）推論エンジン（Phase M5-XT ゼロ重みスクラッチ FP8 XMX Prefill・`WG=16 R2` Verify・4-Gear ヒステリシス・Hybrid `blk.40` MTP-3・`EvictionGuard`） |
| `architec-vision.exe` | `--version`, `--selftest`, `--mmproj <gguf>`, `--model <gguf>`, `--max-tokens <N>`, `--threads <N>`, `--gpu`（任意） | 純 CPU マルチモーダル画像エンコーダ（Qwen3.8 / Qwen4 対応、3 ISA 自動選択、常駐 VRAM `0`） |
| `architec-launcher.exe` | `--version`, `--selftest`, `--check-env`, `--headless-build`, `--headless-run`, `--gui-smoke-ms <ms>` | 純 Win32 GUI ランチャー（詳細は [GUI 説明書](GUI.ja.md)） |
| `architec-device.exe`, `architec-gguf.exe`, `architec-dequant.exe`, `architec-plan.exe` | `--json`, `<file.gguf>`, `--vram`, `--max-context` 等 | SYCL/CPU 診断、GGUF 検査、逆量子化単体検証、VRAM 配置計画試算用の独立 CLI ツール群 |


## 5. Python 管理・監査・梱包ツール（`tools/`）

```bat
python tools\prepare_model.py --list-models
python tools\prepare_model.py --list-gpu-presets
python tools\prepare_model.py --model qwen4-35b-a3b --gpu-preset pro-b70-32gb
python tools\prepare_model.py --gpu-preset arc-140v-uma-32gb
python tools\make_draft_vocab.py --gguf data\models\qwen4_35b_a3b_ud_iq4_xs\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out data\draft_vocab_ja_32768.bin --size 32768
python tools\calibrate_cvec.py --engine bin\architec-q4.exe --pack models\packs\qwen4_35b_a3b_ud_iq4_xs --preset over_refusal --output models\control_vectors\qwen4-2048d-selfcalib-over_refusal.gguf
python tools\calibrate_mg_cvec.py --engine bin\architec-mg.exe --model data\models\muse-glimmer-1.5\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --out data\models\muse-glimmer-1.5\mg-6656d-selfcalib-over_refusal.gguf
```

| スクリプト | 主なフラグ | 用途 |
|---|---|---|
| `tools/prepare_model.py` | `--model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b,qwen4-35b-a3b-iq4-xs,m5-nano}`, `--list-models`, `--list-gpu-presets`, `--gpu-preset {b570-10gb,b580-12gb,pro-b50-16gb,pro-b60-24gb,pro-b65-32gb,pro-b70-32gb,arc-140v-uma-32gb}`, `--draft-vocab <path\|off>`, `--loop-adapter`, `--cvec-from <path>`, `--vram-budget-mib <N>`, `--write-config-only`, `--skip-download`, `--no-vision`, `--check-only` | モデルシャード取得・エキスパートパック変換・`mmproj` 変換・UMA `draft_vocab` 自動生成・`config\architec.json` 生成 |
| `tools/calibrate_ds4_ja_profile.py` | `--ds4-exe <exe>`, `--pack-dir <dir>`, `--out-profile <bin>`, `--base-profile <init.bin>`, `--blend-ja-weight <0.65>`, `--blend-k <600>`, `--blend-only <raw.bin>`, `--no-blend`, `--dry-run` | `ArcHitecture-X` 向けクリーン 24 課題日本語＋実務 `STRP v1` プロファイル較正＆`expert-profile-init.bin` RRF ハイブリッド合成（`architec-ds4.exe` は `learned → ja-v1 → init` 順で自動検出） |
| `tools/calibrate_ds4_dspark_ja_head.py` / `tools/ds4_quantize_dense_trunk.py` | `--ds4-exe`, `--quant-exe`, `--mode {conf_only,markov_only,both}` / `--preset {tier1_shexp,tier2_shexp_mla}`, `--dry-run` | `ArcHitecture-X` 向け実験オプトインツール：DSpark 出力段日本語自己蒸留 GGUF パッチャ／選択的 Dense Trunk `Q4_K` 変換器（既定本番は原本 `dense.bin`/`dspark` を無改変維持） |
| `tools/calibrate_cvec.py` | `--engine <exe>`, `--pack <dir>`, `--tokenizer <dir>`, `--model-family {auto,m5,ds4}`, `--preset {over_refusal,ja_natural,composite,creative_v4,custom}`, `--rank {auto,1..6}`, `--basis-mode`, `--apply-target`, `--pass2-on-policy` / `--no-pass2-on-policy`, `--output <gguf>` | 純標準ライブラリ単一モデル自己校正 Control Vector 生成（Qwen3.8 `2560d` / Qwen4 `2048d` / DS4 `5120d` / M5 `3072d` v4 自動ルーティング） |
| `tools/calibrate_mg_cvec.py` / `tools/import_mg_cvec_recipe.py` / `tools/inspect_mg_gguf.py` | `--engine <exe>`, `--model <gguf>`, `--out <gguf>`, `--seed-gguf <gguf>` | `ArcHitecture-MG` 専用 `6656d` Dual-Mode CVec 自己校正・軽量レシピ取込・MG GGUF QAT/量子化系統検査 |
| `tools/import_m5_cvec_recipe.py` | `--recipe <json>`, `--out <gguf>` | `ArcHitecture-M5` 向け公開軽量 CVec v4 レシピ変換＆直交ハイブリッド合成 |
| `tools/make_draft_vocab.py` / `tools/build_pack.py` | `--gguf`, `--out`, `--size 32768` / `--layers`, `--experts` | 頻度校正 `draft_vocab` 生成（JIS CP932 100% 保護）／MoE エキスパートパック変換 |
| `tools/audit_zero_deps.py` / `tools/audit_avx512_isa.py` / `tools/package_release.py` / `tools/generate_launcher_icon.py` | `--repo`, `--binary`, `--build-dir`, `--version`, `--verify` | 20 ゲートゼロ依存監査（PE Imports・Git 履歴込）、AVX-512 ISA 監査、決定論リリース ZIP 梱包＆検証、4 サイズ `.ico` 生成 |


## 6. HTTP API エンドポイント（`:8080`）

| メソッド ＆ パス | 用途 |
|---|---|
| `GET /health` | 稼働準備状態確認（`{"loaded": true, "status": "ok"}`） |
| `GET /metrics` | エンジンバージョン・`expert_slots`・`vram_free_mib`・`batch_slots`・`active_slots`・`uptime_s`・`vision`・`runtime_control`・`conversations`・`structured_outputs`・`engine_failure` |
| `GET /v1/models` / `GET /v1/models/<id>` | OpenAI 互換モデル一覧・個別参照（正規 `architec-*` および旧 `xe-strata-*` エイリアス両対応） |
| `GET /v1/internal/cvec` / `POST /v1/internal/cvec` | Control Vector 状態取得および再起動なしでの実行時スケール（`scale`, `scale2`）動的更新 |
| `POST /v1/chat/completions` | チャット推論：**OpenAI `role: "developer"`**（`DS4.1` / `ChatML` / `Qwen` / `M5` / `MG` 全系統で正規システム命令へ安全マッピング）・`stream: true`（SSE）・`tools`（並列 Tool Calling 含む）・`image_url`（`data:` Vision）・`response_format`（`json_object` / 厳格 `json_schema`）・`top_nsigma`・`reasoning_effort`（`ArcHitecture-X` では `low`/`minimal` 指定時にネイティブ Inline Thinking Budget Close を自動起動）・`thinking_budget` / `reasoning_budget_tokens`・`cvec_scale` / `cvec_scale2` |
| `POST /v1/tokenize`（別名 `/tokenize`） | テキストのトークン数およびトークン ID 列を返却 |
| `GET /v1/conversations` / `DELETE /v1/conversations/<id>` | 保存済み会話スナップショット一覧取得（物理パス非露出）・指定 ID 削除 |

実行例（OpenAI `role: "developer"` ＋ 厳格 `json_schema` 構造化出力）：

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "architec-ud-iq4-xs",
  "messages": [
    {"role": "developer", "content": "Always reply concisely using the requested schema."},
    {"role": "user", "content": "Return the answer for 37*24."}
  ],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "math_answer",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": false
      }
    }
  },
  "temperature": 0.0,
  "max_tokens": 48
}'
```


## 7. 主な環境変数 ＆ Kill-Switch

| 環境変数 | 効果 |
|---|---|
| `ZES_ENABLE_SYSMAN=1` | Intel Arc の Level Zero Sysman VRAM 計測を有効化（必須） |
| `ARCHI_API_KEY=<secret>` | `:8080` API の Bearer / `X-API-Key` 認証を有効化 |
| `ARCHI_MTP_ADAPTIVE_WINDOW=0\|auto\|on\|off\|b70` | `architec.exe` / `architec-q4.exe` の 3 プロファイル MTP 適応窓ヒステリシスの上書き／無効化 Kill-Switch（`0` で無効化） |
| `ARCHI_HC_Q8=1\|0` | `architec-q4.exe` の BF16 HC 射影 Q8 化（UMA 環境では未指定時に自動 `1` で `0.62 GiB` 還元、明示 `0` で無効化） |
| `ARCHI_UMA_DISABLE=1` | `ArcHitecture-S` の iGPU UMA 自動ポリシー（動的 DXGI・4 層安全ガード含む）を強制無効化する Kill-Switch |
| `ARCHI_UMA_WDDM_CAP_MIB=<M>` / `ARCHI_UMA_RESERVE_MIB=<M>` / `ARCHI_UMA_GRAPH_RESERVE_MIB=<M>` / `ARCHI_UMA_L2_MIB=<M>` | 258V / UMA の WDDM 上限・OS 予備メモリ・グラフ予約枠（部分常駐既定 `3072 MiB`）・L2 キャッシュ容量の上書き |
| `ARCHI_MG_UMA_DISABLE=1` / `ARCHI_MG_MIXED_PAIR=0` | `architec-mg.exe` の UMA 部分マップ自動縮退無効化／異種ペア `T=1` GEMV キルスイッチ |
| `ARCHI_Q4_BUFFERED_IO=1` | `architec-q4.exe` の `blk.40` MTP 非バッファ Direct-I/O ロードの退避スイッチ |
| `ARCHI_LANG_GUARD=0` / `ARCHI_LANG_GUARD_V2_LEX=0` / `ARCHI_LANG_GUARD_THINK_LITE=0` | Language Guard v2 本体・拡張語彙分類・`<think>` Think-Lite の各 Kill-Switch |
| `ARCHI_TOP_NSIGMA=<f>` | `architec-q4.exe` の既定 Top-$n\sigma$ 閾値（`<= 0` で Kill-Switch；Qwen4 既定 `1.2`） |
| `ARCHI_EPHEMERAL=1` | ゼロディスク機密 `--ephemeral` モードを有効化 |
| `ARCHI_CVEC_ENABLE=0` | Runtime Control Vector の読込・実行を強制無効化する Kill-Switch |
| `ARCHI_VRAM_BUDGET_MIB=<M>` / `ARCHI_MTP_DISABLE=1` / `ARCHI_MTP_DRAFT_VOCAB=<path\|off>` / `ARCHI_BATCH_DISABLE=1` | `architec-q4.exe` の連続 VRAM 上限・内蔵 MTP 無効化・`draft_vocab`・並列無効化 |
| `ARCHITEC_DISABLE_LOOP=1` / `ARCHITEC_DISABLE_LOOP_FUSION=1` / `ARCHITEC_DISABLE_LOOP_ADAPTIVE=1` | Adaptive Looped（`F-loop`）実行・融合・動的パス選択の各 Kill-Switch |
| `ARCHI_FORCE_AVX2=1` / `ARCHI_NO_AVXVNNI=1` / `ARCHI_FORCE_GENERIC_GPU=1` / `ARCHI_LOW_RAM_PROFILE=1\|0` | CPU ISA 強制・Arc Pro B65 汎用 GPU 互換モード・`low-ram-32g` 強制切替 |
| `ARCHI_VISION_TIMEOUT_S=<sec>` | 外部 Vision ランナーのタイムアウト秒数（既定 `60` 秒） |

関連ドキュメント：[GUI 説明書](GUI.ja.md) | [ビルド手順](BUILD.ja.md) | [ベンチマーク結果](BENCHMARKS.ja.md) | [アーキテクチャ・技術詳細](ARCHITECTURE.ja.md)
