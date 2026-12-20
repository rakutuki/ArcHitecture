<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — CLI 説明書・コマンドリスト

[English](CLI.md) | **日本語**

本ドキュメントは **ArcHitecture-core v1.14.0** の全 CLI エントリポイント、バッチスクリプト、API サーバー引数、推論エンジンオプション（`architec.exe`・`architec-q4.exe`・`architec-ds4.exe`・`architec-m5.exe`・`architec-vision.exe`・`architec-launcher.exe`）、補助ツール、HTTP API エンドポイント、および環境変数／Kill-Switch の一覧です。


## 1. ルート・バッチスクリプト（Windows）

リポジトリルート、または展開済みバイナリ ZIP のルートから実行します：

| コマンド | 機能と主なフラグ |
|---|---|
| `setup.bat` | ワンストップ導入ウィザード（環境診断・`.venv` 作成・`bin\architec.exe` 不在時のオフラインビルド・モデル導入）。フラグ：`--check-only`, `--skip-build`, `--skip-model`, `--yes` |
| `build.bat` | Intel oneAPI `icx` ＋ Ninja ＋ CMake によるオフラインビルド。フラグ：`--preset generic-x86_64-v3`（既定）\| `--preset zen5-b70-native`, `--test`, `--no-test` |
| `download_model.bat` | 対話型モデルダウンローダ＆パック変換（`tools\prepare_model.py` ラッパー）。引数なしで 6 モデル一覧を表示（Enter = `auto`）。引数指定時はそのまま転送（例：`download_model.bat --model qwen4-35b-a3b`） |
| `start.bat` | `.venv` と oneAPI を有効化し、`ZES_ENABLE_SYSMAN=1` を設定して `own\serve\server.py --engine architec --config config\architec.json --port 8080` を起動 |


## 2. OpenAI 互換 API サーバー（`own/serve/server.py`）

```bat
python own\serve\server.py --engine architec --config config\architec.json --port 8080
```

| フラグ | 既定値 / 選択肢 | 説明 |
|---|---|---|
| `--engine` | `architec` | エンジン種別（`config["exe"]` に応じて `architec.exe` / `architec-q4.exe` の双方を統一制御） |
| `--config <path>` | — | サーバー設定 JSON のパス（例：`config\architec.json`） |
| `--host <ip>` | `127.0.0.1` | バインド IP（`0.0.0.0` で LAN 公開する場合は必ず `ARCHI_API_KEY` を設定） |
| `--port <port>` | `8080` | 待受 TCP ポート |
| `--api-key <key>` | *(無効)* | `Authorization: Bearer <key>` または `X-API-Key: <key>` 認証を有効化（`ARCHI_API_KEY` でも指定可） |
| `--tokenizer <dir>` | *(設定ファイル値)* | トークナイザディレクトリを上書き指定 |
| `--vision <path>` | *(設定ファイル値)* | Vision ランナー設定を上書き指定 |
| `--keepwarm-s <sec>` | `25` | アイドル時 keepwarm 間隔（秒）。Windows WDDM の約 60 秒 VRAM 退避を防止 |
| `--lang-guard` | `off` \| `auto` \| `ja` \| `ja-soft` \| `ja-hard` | 動的日本語 Language Guard v2 モード（Qwen3.8 は既定 `off`、Qwen4 は `prepare_model.py` で `auto`・`relax_consecutive_hits=0`・Think-Lite 既定有効；厳格遮断時は `ja-hard` を使用） |
| `--lang-guard-think` | *(フラグ)* | `<think>` ブロック内にもフル強度の Language Guard を適用（Qwen4 `auto` 既定では `<think>` 内は Think-Lite `0.5x` 静的異言語減算＋英数コード無制限） |
| `--top-nsigma <val>` | `-1.0`（OFF） | `architec-q4.exe` の既定 Top-$n\sigma$ 閾値（Qwen4 は `prepare_model.py` で既定 `1.2`；`ARCHI_TOP_NSIGMA=-1` で設定上書き無効化可） |
| `--default-reasoning-effort <lvl>` | `auto` \| `none` \| `low` \| `medium` \| `high` \| `max` | リクエスト省略時の既定 Reasoning Effort（`ArcHitecture-M5` で `none` 指定時は思考をスキップし約 `0.26 s` 即答） |
| `--max-think-frac <f>` | `0.75`（M5） | `max_tokens` に対する `<think>` の上限比率（`architec-m5.exe` / サーバー共通） |
| `--ephemeral` / `--no-ephemeral` | *(無効)* | ゼロディスク機密モード（ログ・会話・プロファイル等のディスク書込 `0 B`＋終了時 `SecureZeroMemory` 消去） |
| `--cvec-enabled` | `off` \| `on` | Runtime Control Vector の有効化（既定 `off`） |
| `--cvec-preset` | `auto` \| `off` | `--cvec-path` 未指定で有効化時に `models\control_vectors\` から一致する `2560d` / `2048d` `.gguf` を自動選択（既定 `auto`）。自己校正 GGUF に `controlvector.recommended_scale`・`recommended_scale2` / `scale2_ratio`（Rank-2）や有効層メタデータがある場合は自動採用し、既存教師 GGUF は `1.0`・`4..44` / `4..36` を維持 |
| `--cvec-path <gguf>` | — | 利用者用意または `tools/calibrate_cvec.py` 生成の Control Vector `.gguf` パス（未上書き時は埋め込み推奨スケール・層範囲を自動連動） |
| `--cvec-scale <f>` | `1.0` *(自己校正 GGUF 時は埋め込み推奨値)* | 既定の適用強度（明示指定時は GGUF メタデータより優先；リクエストごとに `cvec_scale` で連続上書き可）。Rank-2 GGUF の第 2 軸は `--cvec-scale2` 未指定時に連動（`scale2 = scale * scale2_ratio`） |
| `--cvec-scale2 <f>` | 連動（`scale * scale2_ratio`） | Rank-2 第 2 軸の独立スケール（明示指定時も二重スケールにならない；リクエストごとに `cvec_scale2` / `control_vector.scale2` で連続上書き可） |
| `--cvec-mode` | `project` \| `add` | 直交射影（`project` 推奨）または加算（`add`） |
| `--cvec-dir` | `per-layer` \| `shared` | 層別方向（`per-layer` 推奨）または全層共通（`shared`） |
| `--cvec-layers <a-b>` | `4-44` / `4-36` *(自己校正 GGUF 時は埋め込み層範囲)* | 適用層範囲（明示指定時は GGUF メタデータより優先；既存教師 GGUF は Qwen3.8 `4-44` / Qwen4 `4-36`） |
| `--conversation-save <dir>` | *(設定ファイル値)* | 会話 KV スナップショット保存先（`--conversation-save-compress` で `ACZ1` 圧縮） |
| `--expert-profile <file>` / `--expert-profile-save <file>` | *(設定ファイル値)* | 学習済み MoE エキスパートプロファイルの読込／自動保存（`--expert-profile-save-every N`） |


## 3. 推論エンジン本体（`architec.exe` ＆ `architec-q4.exe`）

両エンジンは基本 CLI 契約を共有し、`architec-q4.exe` は Qwen4 向けの VRAM 予算制御・`--ple-io`・マルチスロット並列・Top-$n\sigma$・Adaptive Looped（`F-loop`）オプションを追加サポートします。

### 3.1 共通主要オプション（`architec.exe` / `architec-q4.exe`）

| 分類 | フラグ | 説明 |
|---|---|---|
| **情報・動作モード** | `--version`, `--help`, `--serve` | バージョン／ヘルプ表示、または JSON-line IPC サーブモード起動（`server.py` から使用） |
| **モデル指定** | `--pack <dir>`, `--native <gguf>`, `--ple-gguf <gguf>`, `--mtp <dir\|auto\|off>` | エキスパートパック・本体 GGUF Shard 1・PLE/Engram GGUF・MTP ドラフトヘッド（`architec-q4.exe` の `auto` は内蔵 `blk.40 Q5_K` を直読） |
| **コンテキスト・KV** | `--max-context <N>`, `--kv <int8\|q4\|bf16>`, `--kv-grow`, `--no-kv-grow` | 最大コンテキスト長（`65536` / `131072` / `262144` 等）および KV キャッシュ量子化 |
| **VRAM・キャッシュ** | `--expert-cache <auto\|N>`, `--expert-profile <file>`, `--expert-profile-save <file>`, `--pcie-frac <f>`, `--prefill <auto\|...>` | 常駐エキスパート枠数（`auto` は空き VRAM 動的プローブ）・学習プロファイル・PCIe 配分・Prefill 方式 |
| **投機デコード** | `--spec <N>`, `--spec-min-p <f>`, `--suffix-draft <N>`, `--lookup-chain <N>`, `--mtp-hnorm <pooled\|...>` | 投機窓サイズ（Qwen3.8: `4`, Qwen4: `5`）および Suffix / Lookup ドラフト設定 |
| **サンプリング** | `--temperature <f>`, `--top-p <f>`, `--top-k <N>`, `--greedy`, `--seed <N>`, `--max-new <N>` | CLI 直接推論（`--tokens` / `--tokens-file`）時のサンプリング制御 |
| **会話キャッシュ** | `--conversation-cache-mib <M>`, `--conversation-cache-min-free-mib <M>`, `--conversation-save <dir>`, `--conversation-save-compress`, `--prompt-cache-tail`, `--prompt-cache-spread` | RAM 内およびディスク（`ACZ1` 圧縮）会話 KV チェックポイント制御 |
| **Control Vector** | `--control-vector <gguf>`, `--control-vector-scaled <gguf:scale>`, `--control-vector-layer-range <A> <B>`, `--cvec-scale2 <f32>`, `--cvec-mode <project\|add>`, `--cvec-dir <per-layer\|shared\|single:L>`, `--cvec-tap-in <acvi>`, `--cvec-tap-out <acvt>` | ランタイム Control Vector 注入（未指定時は追加 VRAM `0 B`；`--cvec-scale2` は Rank-2 第 2 軸スケールで、既定は `project` 時 `scale * scale2_ratio`・`add` 時 `0`）および自己校正用バッチ残差タップ（`--cvec-tap-in/out`；通常推論時は完全非干渉・SPIR-V 変更 `0 B`）。エンジン本体の層範囲は空白区切り 2 整数（例：`--control-vector-layer-range 4 36`） |
| **Vision** | `--vision` | `--serve` モードでマルチモーダル埋め込み入力を有効化 |
| **計測・診断** | `--stats`, `--stage-timing`, `--hw-bench`, `--kernel-bench`, `--no-capture` | 性能計測・プロファイリング用フラグ |

### 3.2 `architec-q4.exe` 専用オプション（`ArcHitecture-F` / `F-loop` / `Small`）

| フラグ | 既定値 / 選択肢 | 説明 |
|---|---|---|
| `--ple-io <direct\|mmap>` | `direct` | 単独または同梱 Engram PLE テーブルに対する非バッファ SSD 直接読込（常駐 WS を最小化） |
| `--vram-budget-mib <M>` | *(自動)* | 連続 VRAM 上限（MiB）。例：10 GB Arc B570 向け `9728`、12 GB Arc B580 向け `11776` |
| `--batch <auto\|0\|1..8>` | `auto` | マルチスロット並列実行（`0` は 1 スロット逐次強制、`auto` は B70 32 GB で 64K 時 4 並列・128K 時 3 並列を自動承認し 10 GB では自動で 1 スロットへ安全縮退） |
| `--batch-mtp` / `--no-batch-mtp` | 有効 | マルチスロット並列時の内蔵 MTP 有効／無効切替 |
| `--draft-vocab <path\|off>` | *(dGPU 既定 off / UMA は `32K` 推奨)* | 頻度校正 MTP ドラフト語彙サブセット（`tools/make_draft_vocab.py` で生成；GPU ロード前にホスト側で全 ID 範囲・重複検証、`off`/`none`/`0` で 0-ULP フル語彙維持） |
| `--top-nsigma <val>` | `-1.0`（OFF） | 生ロジット標準偏差に基づく Top-$n\sigma$ 切り捨て（高温 `T=1.0` 思考＋`--lang-guard auto` 時は `1.2` 推奨） |
| `--loop-adapter <path>` | *(なし)* | `loop_sidecar.safetensors`（`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`）を指定し `ArcHitecture-F-loop` を有効化 |
| `--loop-mode <off\|auto\|fixed>` | `auto`（`--loop-adapter` 未指定時は実効 `off`） | Adaptive Looped 動作モード（`auto` = 適応 1〜3 パス `Auto` Gear / `fixed` = `--loop-passes` 固定） |
| `--loop-passes <1\|2\|3>` | `3` | `auto` 時の最大パス数、または `fixed` 時の固定循環深度 |
| `--loop-cache-mode <commit_p1\|isolated>` | `commit_p1` | 1×KV キャッシュ方針（`commit_p1` は Pass 1 の KV のみコミットし 128K/252K でも KV 追加増加 `0 MiB` を維持、`isolated` は診断用パス分離） |
| `--loop-prefill <same\|off>` | `same` | Prefill 時のループ深度方針（`same` は設定済みループ深度を適用、`off` は Prefill 時ループ無効） |
| `--loop-tau-p1 <f>`, `--loop-tau-p2 <f>` | `2.536153` / `2.607781`（範囲 `[0, 4]`） | `Auto` Gear の Pass 1 / Pass 2 早期終了シンドローム閾値 |
| `--loopcd-omega <f>`, `--loopcd-ref <first\|prev>` | `0.0`（OFF） / `first` | 任意の `LoopCD-Hidden` コントラスト重みと基準パス |


## 4. Vision ランナー ＆ 補助 CLI バイナリ

| 実行ファイル | 主なフラグ | 用途 |
|---|---|---|
| `architec-vision.exe` | `--version`, `--selftest`, `--mmproj <gguf>`, `--model <gguf>`, `--max-tokens <N>`, `--threads <N>`, `--gpu`（任意） | 純 CPU マルチモーダル画像エンコーダ（3 ISA 自動選択：`avx512`/`avxvnni`/`avx2`・常駐 VRAM 0） |
| `architec-ds4.exe` | `--serve`, `--pack-dir <dir>`, `--mirror-experts <file>`, `--engram-gguf <file>`, `--dspark-gguf <file>`, `--l2-gb <G>`, `--vram-reserve-gb <G>`, `--max-context <N>`, `--selftest` | 独立 3 階層 `ArcHitecture-X`（`DeepSeek-V4.1-Flash-1214` 748B）推論エンジン（Dual-NVMe ストリーミング・ロスレス DSpark・VRAM 退避ガード内蔵） |
| `architec-ds4-vision.exe` | `--serve`, `--selftest`, `--mmproj <gguf>`, `--model <gguf>`, `--threads <N>` | `ArcHitecture-X` 専用純 CPU `DeepSeek-ViT` マルチモーダル画像エンコーダ（常駐 VRAM `0 B`、`Q8_0` 重み × `FP32` 活性） |
| `architec-m5.exe` | `--serve`, `--model <gguf>`, `--max-context <N>`（`32768`）, `--trunk-precision <fp8\|bf16>`, `--vram-min-free-mib <M>`（`1250`）, `--prefill-chunk <N>`（`512`）, `--pack-cache <path>`, `--expert-profile <json>`, `--dump-expert-freq <json>`, `--max-think-frac <f>`（`0.75`）, `--no-graph`, `--control-vector-scaled <gguf:scale>`, `--selftest` | 独立 MIT **`ArcHitecture-M5`**（`Mistral 5 Nano Preview` 95B-A7B `MXFP4`・テキスト専用）推論エンジン（Xe2 XMX DPAS・Doorbell SYCL Command Graph・ゼロコミット `ro_map` パックキャッシュ `m5_v3_fastload.pack`・2 層エキスパートプロファイル `assets/m5-expert-profile-factory.json`） |
| `architec-launcher.exe` | `--version`, `--selftest`, `--check-env`, `--headless-build`, `--headless-run`, `--gui-smoke-ms <ms>` | 純 Win32 GUI ランチャー（詳細は [GUI 説明書](GUI.ja.md)） |
| `architec-device.exe` | `--json`, `--cpu`, `--selftest` | SYCL / Level Zero GPU・Xe2 機能・CPU ISA の検出診断 |
| `architec-gguf.exe` | `<file.gguf>` | GGUF メタデータおよびテンソル構成のオフライン検査 |
| `architec-dequant.exe` | *(セルフテスト)* | 独立 CPU 逆量子化カーネルの単体検証 |
| `architec-plan.exe` | `--vram`, `--max-context`, `--dense`, `--embd`, `--state`, `--pool`, `--workspace`, `--help` | VRAM・エキスパート枠配置計画のオフライン試算 |


## 5. Python 管理・監査・梱包ツール（`tools/`）

```bat
python tools\prepare_model.py --list-models
python tools\prepare_model.py --list-gpu-presets
python tools\prepare_model.py --model qwen4-35b-a3b --gpu-preset pro-b70-32gb
python tools\prepare_model.py --model qwen4-35b-a3b --loop-adapter
python tools\prepare_model.py --gpu-preset arc-140v-uma-32gb
python tools\make_draft_vocab.py --gguf data\models\qwen4_35b_a3b_ud_iq4_xs\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out data\draft_vocab_ja_32768.bin --size 32768
python tools\calibrate_cvec.py --engine build\architec-q4.exe --pack models\packs\qwen4_35b_a3b_ud_iq4_xs --preset over_refusal --output models\control_vectors\qwen4-2048d-selfcalib-over_refusal.gguf
python tools\prepare_model.py --write-config-only --model ud-iq4-xs
```

| スクリプト | 主なフラグ | 用途 |
|---|---|---|
| `tools/prepare_model.py` | `--model {auto,ud-iq4-xs,iq3-s,gyro-m,qwen4-35b-a3b,qwen4-35b-a3b-iq4-xs,m5-nano}`, `--list-models`, `--list-gpu-presets`, `--gpu-preset {b570-10gb,b580-12gb,pro-b50-16gb,pro-b60-24gb,pro-b65-32gb,pro-b70-32gb,arc-140v-uma-32gb}`（エイリアス：`arc-140v`, `140v`, `258v`, `core-ultra-200v`, `uma-32gb`, `small`）, `--draft-vocab <path\|off>`, `--loop-adapter`, `--cvec-from <path_or_https_url>`, `--vram-budget-mib <N>`, `--write-config-only`, `--skip-download`, `--no-vision`, `--check-only`, `--root <dir>`, `--hf-token <token>` | モデルシャード取得（レジューム対応）・エキスパートパック変換（`m5-nano` は `MXFP4` GGUF を SHA-256 検証付き直読）・`mmproj` の `Q8_0` 変換・UMA プリセット時の `data/draft_vocab_ja_32768.bin` 自動生成・任意 `F-loop` アダプタ取得・`config\architec.json` 生成 |
| `tools/calibrate_cvec.py` | `--engine <exe>`, `--pack <dir>`, `--tokenizer <dir>`, `--model-family {auto,m5}`（既定 `auto`）, `--preset {over_refusal,ja_natural,composite,creative_v4,custom}`, `--legacy-over-refusal-pairs`, `--allow-experimental-preset`, `--pairs <jsonl>`, `--output <gguf>`, `--max-pairs <N>`, `--max-anchors <N>`（既定 `54`）, `--probe-tokens <N>`（既定 `4`）, `--tap-chunk-size <N>`, `--tap-chunk-tokens <T>`, `--smoke-max-new <N>`（既定 `32`）, `--rank {auto,1..6}`（既定 `auto`）, `--basis-mode {auto,per-block-v4,cross-layer-svd,per-layer}`, `--apply-target {auto,block_end,branch_writes}`, `--pass2-on-policy` / `--no-pass2-on-policy`, `--layer-window {auto,legacy,S:E}`（既定 `auto`）, `--think-prefix {auto,none,<text>}`（既定 `auto`）, `--recommended-scale <f>`, `--recommended-scale2..6 <f>`, `--scale2..6-ratio <f>`, `--extra-arg=<arg>`, `--summary-json <path>`, `--skip-smoke`, `-v/--verbose` | 外部派生モデル・外部パッケージ依存ゼロ（純標準ライブラリ）の単一モデル自己校正 Control Vector 生成。非 M5 系（`Qwen3.8` / `Qwen4` / `DeepSeek-V4.1`）では従来の Dual-Mode Rank-2 校正（64 対＋40 アンカー、因果中盤層窓 `[round(0.20 N), round(0.825 N)]`、`over_refusal`・`composite` は `1.25 / 1.0625` 比 `0.85`、`ja_natural` は `0.45 / 0.0`；非 M5 での `--preset creative_v4` 直指定は `--allow-experimental-preset` 必須）を維持。`ArcHitecture-M5`（`--model-family m5` または Tekken v15 tokenizer 自動検出）では `--preset over_refusal` / `composite` が自動的に v4 創作バンドル（48 対＋54 保護アンカー）・`per-block-v4` Rank-5（`B08..B36`）・`branch_writes`・Pass-2 On-Policy 洗練（実機非 UMA タップ時既定 ON、`--no-pass2-on-policy` でスキップ可、旧 64 対は `--legacy-over-refusal-pairs`、`--preset creative_v4` は後方互換エイリアス）へ連動し、3 段階セルフチェック後に `.part` アトミック確定を実行 |
| `tools/make_draft_vocab.py` | `--gguf <path>`, `--out <bin>`, `--size <N>`（既定 `32768`）, `--profile {ja-code-en,ja-heavy,en-code}`, `--corpus <files...>`, `--stats-json <path>` | 純 Python 標準ライブラリで GGUF v2/v3 から特殊トークン・バイト・日本語かな・JIS CP932 単漢字を 100% 保護した頻度校正 `draft_vocab` を生成 |
| `tools/build_pack.py` | `--layers <N>`, `--experts <N>` | GGUF の MoE エキスパート重みを `experts.bin` 形式へ変換 |
| `tools/audit_zero_deps.py` | `--repo <dir>`, `--binary <exe>...`, `--json-out <file>`, `--archive-mode` | 20 ゲートゼロ外部依存・ライセンス・由来タグ・PII・PE Imports 監査 |
| `tools/audit_avx512_isa.py` | `--build-dir <dir>` | 汎用 `x86-64-v3` オブジェクト群への AVX-512 命令混入 `0 件` 検証 |
| `tools/package_release.py` | `--build-dir <dir>`, `--out-dir <dir>`, `--version <ver>`, `--target-arch <arch>`, `--verify` | 決定論的ソース＆バイナリ配布 ZIP 生成および改ざん／同梱ゼロ検証（`dll=0, gguf=0, safetensors=0`） |
| `tools/generate_launcher_icon.py` | `--out <ico>`, `--check`, `--dump-png-dir <dir>` | 標準ライブラリのみで 4 サイズ（`16/32/48/256 px`）Win32 `.ico` を決定論生成・照合 |

> **注意（`ArcHitecture-H` 自己校正時の空き物理 RAM）**: `tools/calibrate_cvec.py` で `Qwen3.8-Flash-Next`（`2560d`）のフル自己校正を実行する際、64 GB RAM 環境でも一時的に空き物理 RAM が `1 GiB` 未満（実測 `0.26〜0.85 GiB`）まで低下するため、実行前に他の大容量アプリケーションを閉じてください。


## 6. HTTP API エンドポイント（`:8080`）

| メソッド ＆ パス | 用途 |
|---|---|
| `GET /health` | 稼働準備状態確認（`{"loaded": true, "status": "ok"}`） |
| `GET /metrics` | エンジンバージョン・`expert_slots`・`vram_free_mib`・`batch_slots`・`active_slots`・`uptime_s`・`vision`・`runtime_control`・`conversations`・`structured_outputs`・`engine_failure` |
| `GET /v1/models` / `GET /v1/models/<id>` | OpenAI 互換モデル一覧・個別参照（正規 `architec-*` および旧 `xe-strata-*` エイリアス両対応） |
| `GET /v1/internal/cvec` | Control Vector 状態（ランク・実効スケール・層範囲・埋め込みメタデータ）の取得 |
| `POST /v1/internal/cvec` | 再起動なしで実行時 Control Vector 状態（`scale`・`scale2`）を更新。`scale` のみで `scale2` を省略すると第 2 軸は連動モードに戻る |
| `POST /v1/chat/completions` | チャット推論：`stream: true`（SSE）・`tools`（Tool Calling）・`image_url`（`data:` Vision）・`response_format`（`json_object` / 厳格 `json_schema`）・`top_nsigma`・`reasoning_effort`・`cvec_scale`・`cvec_scale2`（または `control_vector.scale2`） |
| `POST /v1/tokenize`（別名 `/tokenize`） | テキストのトークン数およびトークン ID 列を返却 |
| `GET /v1/conversations` | 保存済み会話スナップショット一覧取得（物理パス非露出） |
| `DELETE /v1/conversations/<id>` | 指定 ID の保存済み会話スナップショットを削除 |

実行例（厳格 `json_schema` 構造化出力）：

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "architec-ud-iq4-xs",
  "messages": [{"role": "user", "content": "Return the answer for 2+2."}],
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
| `ARCHI_LANG_GUARD=0` | Language Guard を強制無効化する Kill-Switch |
| `ARCHI_LANG_GUARD_V2_LEX=0` | Language Guard v2 拡張語彙分類（`ja_zh_variant` / `ja_zh_lex` / ハングル UTF-8 断片 / `space_en_func`）を無効化する Kill-Switch |
| `ARCHI_LANG_GUARD_THINK_LITE=0` | `<think>` 内 Think-Lite（`0.5x`）ガードを無効化する Kill-Switch |
| `ARCHI_TOP_NSIGMA=<f>` | `architec-q4.exe` の既定 Top-$n\sigma$ 閾値（`<= 0` で設定値を上書き無効化する Kill-Switch；Qwen4 既定 `1.2`） |
| `ARCHI_EPHEMERAL=1` | ゼロディスク機密 `--ephemeral` モードを有効化 |
| `ARCHI_CVEC_ENABLE=0` | Runtime Control Vector の読込・実行を強制無効化する Kill-Switch |
| `ARCHI_VRAM_BUDGET_MIB=<M>` | `architec-q4.exe` の連続 VRAM 上限（MiB） |
| `ARCHI_MTP_DISABLE=1` | `architec-q4.exe` の内蔵 `blk.40` MTP を強制無効化 |
| `ARCHI_MTP_DRAFT_VOCAB=<path\|off>` | `--draft-vocab` の環境変数指定（`off`/`none`/`0` で無効化；明示指定時の不正パスはエラー停止） |
| `ARCHI_UMA_DISABLE=1` | `ArcHitecture-S` の iGPU UMA 自動ポリシーを強制無効化する Kill-Switch（従来 dGPU 経路へ復帰） |
| `ARCHI_UMA_WDDM_CAP_MIB=<M>` / `ARCHI_UMA_L2_MIB=<M>` | Windows WDDM GPU レジデンシ上限（`0` で解除）／WDDM 枠外 L2 Victim/LRU キャッシュ容量（既定最大 `2048 MiB`）の上書き |
| `ARCHI_BATCH_DISABLE=1` | マルチスロット並列を強制無効化（単一スロット化） |
| `ARCHITEC_DISABLE_LOOP=1` | Adaptive Looped（`F-loop`）実行を強制無効化する Kill-Switch |
| `ARCHITEC_DISABLE_LOOP_FUSION=1` | 融合 `rms_blend` エピローグを無効化（診断用） |
| `ARCHITEC_DISABLE_LOOP_ADAPTIVE=1` | `Auto` Gear 動的パス選択を無効化 |
| `ARCHI_FORCE_AVX2=1` / `ARCHI_NO_AVXVNNI=1` | 純 AVX2 経路を強制／AVX-VNNI を無効化 |
| `ARCHI_FORCE_GENERIC_GPU=1` | 汎用動的プローブ GPU 経路を強制（Arc Pro B65 互換モード） |
| `ARCHI_LOW_RAM_PROFILE=1\|0` | `low-ram-32g`（`1`）または `standard`（`0`）を強制（未設定時は物理 RAM `<= 40 GiB` で自動） |
| `ARCHI_VISION_TIMEOUT_S=<sec>` | Vision ランナーのタイムアウト秒数（既定 `60` 秒） |

関連ドキュメント：[GUI 説明書](GUI.ja.md) | [ビルド手順](BUILD.ja.md) | [ベンチマーク結果](BENCHMARKS.ja.md)
