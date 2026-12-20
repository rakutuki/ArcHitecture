<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture Launcher — GUI 説明書

[English](GUI.md) | **日本語**

`architec-launcher.exe` は、**ArcHitecture-core** 専用の純 C++20 ＋ Win32 製 GUI ランチャーです（`MIT` ライセンス・外部 DLL 0・GPU DLL 0・約 0.9 MiB）。バッチスクリプト（`setup.bat`, `build.bat`, `download_model.bat`, `start.bat`）と完全共存でき、起動時ハードウェア診断＆警告・2 階層プロファイル管理（初期 5 種保護＋個人設定）・`ArcHitecture-X` 4 段階 Speed Mode＆4 ステップ導入ガイド・オフラインビルド・モデル選択導入・サーバー起動/安全停止・ランタイム制御・リアルタイムログ・保存済み会話管理を 1 つのネイティブ画面から操作できます。

## 1. 起動方法と基本動作

- **ビルド済みバイナリ ZIP 利用時**：`bin\architec-launcher.exe`（またはルート配置の `ArcHitecture-Launcher.exe`）をダブルクリックして起動します。
- **ソースビルド時**：`build.bat` 実行後、`build\architec-launcher.exe` を起動します。
- **ライト／ダーク切替**：画面右上の切替ボタン（`☀ ライト` / `☾ ダーク`）で即時切替でき、Windows ダークタイトルバーにも自動追従します。
- **実行中の設定ロック**：サーバー稼働中・ビルド実行中・モデル導入中・Control Vector 自動生成中は設定変更が自動ロックされ、不整合を防止します。変更する場合は対象処理を一時停止してください。

## 2. タブ別の操作ガイド

画面は上部のステータス／ライブメトリクスバーと、4 つのタブ（**メイン**・**詳細設定**・**環境・ビルド**・**会話**）で構成されます。

### 2.1 上部ステータスバー ＆ 基本操作

- **状態表示**：`停止中` / `起動中` / `稼働中`（`/health` と `/metrics` から空き VRAM・エキスパートスロット数・稼働時間・エンジンバージョンを自動表示）/ `ビルド実行中` / `モデル導入中` / `Control Vector 自動生成中` を表示します。
- **`▶ サーバー起動`**：ポート空き状況・モデルファイル実在・Control Vector GGUF 次元/層範囲・Adaptive Loop アダプタ有無を事前検証したうえで実行設定を書き出し、Windows Job Object 配下で `own/serve/server.py` と選択エンジン（`architec.exe` / `architec-q4.exe` / `architec-ds4.exe` / `architec-m5.exe`）を起動します。`ArcHitecture-M5` で初回 `--pack-cache` を有効にした場合、`m5_v3_fastload.pack` 生成に約 `150 秒`（「初回高速パック生成中...」を表示・2 回目以降は `15〜16 秒`）かかりますが、ランチャは自動で待機タイムアウトを拡張し誤タイムアウトを防ぎます。
- **`■ 停止`**：Named Event（`ARCHI_SHUTDOWN_EVENT`）によるグレースフル終了を行い、学習済みエキスパートプロファイルや会話キャッシュを安全に保存したうえで子プロセス鎖を確実に終了します。
- **`API URL コピー`**：`http://<Bind IP>:<ポート>/v1` をワンクリックでクリップボードへコピーします（OpenAI 互換クライアントへそのまま貼付可能）。

### 2.2 `メイン` タブ

1. **起動時ハードウェア規模簡易診断 ＆ オーバースペック警告バナー**：
   - 純 Win32 および動的ロード DXGI（PE Import の GPU DLL 0）と `IOCTL_STORAGE_GET_DEVICE_NUMBER` / `IOCTL_STORAGE_QUERY_PROPERTY` により、CPU ISA・専用 VRAM／iGPU UMA・物理 RAM／OS コミット上限・ストレージの物理ディスク番号とバス種別（`NVMe` / `SATA` / `USB`）を診断し、`logs/hardware-diagnosis.json` へ自動出力します。
   - RAM/VRAM 不足・SATA 接続・同一物理 SSD 上の別パーティションミラー・ページファイル不足を検出すると、メイン画面上部に警告バナーと推奨プロファイルを表示し、起動ボタン押下時にも確認ダイアログを出します。
2. **2 階層プロファイル ＆ 基本設定**：
   - **初期プロファイル 6 種（上書き保護ロック付き）**：`X`（DeepSeek-V4.1 748B）・`H`（Qwen3.8 `UD-IQ4_XS`）・`N`（Qwen3.8 `GSQ-RCO-IQ3_S`）・`M5`（`Mistral 5 Nano Preview` 95B-A7B `MXFP4`・テキスト専用）・`L`（Qwen3.8 `Gyro-M TQ2_0` 32 GB）・`S`（Qwen4-35B-A3B 省 VRAM/UMA）を選ぶと下の個別設定へ推奨値が展開されます。
   - **個人プロファイル（`config/profiles/<name>.json`）**：個別調整後に「新規保存...」「上書き保存」「削除」が可能です（初期 5 種および本番 `prod-architec-*.json` は厳格に上書き保護）。
   - **`ArcHitecture-X` 4 ステップ導入ガイド ＆ 4 段階 Speed Mode**：`X 4ステップ導入ガイド` ボタンで本体 NVMe #1・別物理 NVMe #2 ミラー＆バイト一致・DSpark/Tokenizer/Vision・RAM/ページファイルを信号機ステータスで点検できます。Speed Mode は `Lossless (Top-6)`（既定）・`Smart Hybrid`・`Turbo 20+ (Top-5)`・`Max Speed (Top-4)` から選択できます。
   - **モデル**：検出されたモデルパックから選択します。切替時に該当エンジン（`architec.exe` / `architec-q4.exe` / `architec-ds4.exe` / `architec-m5.exe`）・Vision ランナー（`ArcHitecture-M5` はテキスト専用 `images: false`）・既定コンテキスト長・`keepwarm`（`ArcHitecture-X` は `0`）・Control Vector 対象判定（Qwen3.8 `2560d` `4..44` / Qwen4 `2048d` `4..36` / `ArcHitecture-X` `5120d` `4..36` / `ArcHitecture-M5` `3072d` `8..36` Rank-1..6・既定推奨スケール `1.00`・3 段階動作プロファイル `standard`/`creative`/`reasoning`、いずれも既定 OFF）が自動連動します。
   - **Bind IP / ポート / コンテキスト長 / メモリ構成**：ネットワーク待受・コンテキスト上限・`自動` / `標準 (64 GB)` / `ArcHitecture-L (32 GB)` を設定します。
   - **既定温度 (`default_temperature`) ＆ 思考モード / トークン上限**：リクエスト未指定時の既定温度（自動 / `0.0` / `0.6` / 任意数値 `0.0..2.0`）と思考トークン上限（`0: 無制限` / `1024..16384` / `思考OFF [enable_thinking=false]`）を設定できます。`ArcHitecture-M5` 選択時は **Reasoning Effort**（`auto`［既定 `high`］/ `none`［即答 `0.26s`・思考スキップ］/ `low` / `high` / `max`）に自動切替されます。
3. **ランタイム制御**：
   - **日本語出力ガード（他言語混入を抑制）**：ワンクリックで ON/OFF 切替できます（Qwen3.8 は既定 OFF、Qwen4 で ON にすると推奨 `top_nsigma=1.2`・`relax_consecutive_hits=0` が自動連動；OFF 時は 0-ULP 一致・オーバーヘッド 0）。`ArcHitecture-M5` は素で非 CP932 混入 `0` のため非活性（「不要（M5 ネイティブ対応・非 CP932 混入 0）」表示）となります。動作モード詳細は `詳細設定` タブで指定します。
3. **リアルタイムログ**：
   - サーバーおよびエンジンの標準出力をリアルタイム表示します。
   - **`定期チェック(keepwarm)ログを除外`**：約 25 秒間隔の keepwarm 通信ログを非表示にし、除外行数をカウント表示します。
   - **`自動スクロール` / `ログ保存` / `クリア`**：障害調査用ログを `.txt` ファイルへ保存できます。

### 2.3 `詳細設定` タブ

1. **モデル格納フォルダ・設定プロファイル管理**：
   - 既定モデルフォルダの変更、単発パックの参照、既存 JSON 設定の読み込み、`ユーザー設定を保存`、`別名で保存...` が行えます。
2. **日本語出力ガード詳細**：
   - `auto（日本語時のみ自動抑制・推奨）`：Language Guard v2 ソフトペナルティ（`-5.0`）により、話題言及での誤解除を防ぎつつ（誤解除 `0/30`）偽装中華語彙・異体字・`<think>` 経由ドリフト（Think-Lite `0.5x`）を抑止します。語学解説の例示や古典引用を自然に保ちつつ、翻訳・外国語出力依頼では自動解除します（27/27 実証済み）。
   - `ja` / `ja-hard`：常時日本語ガードを適用します（厳格遮断が必要な場合は `ja-hard`［`-100.0`］を使用します）。
   - **機密エフェメラルモード（`--ephemeral`）**：ログ・会話・プロファイル等のディスク書き込みを `0 B` に抑え、終了時に揮発メモリを消去するゼロディスク実行を切り替えられます。
3. **Control Vector ステアリング（既定 OFF・オフライン自己校正対応）**：
   - モデル重み・ベクトルは同梱していないため、利用者用意の `.gguf` または **内蔵ワンクリック自己校正（外部派生モデル・通信不要）** で現在のモデル自身から生成した `.gguf` を使用します。
   - **未配置時のスマート誘導（導線①）**：Control Vector を ON にして適合 `.gguf` が未配置のまま `▶ サーバー起動` を押すと確認ダイアログを表示し、`はい` を選ぶと現在のモデルから自動生成 → 推奨スケール・有効層範囲の自動バインド → そのままサーバー起動まで完結します。
   - **詳細設定タブの自動生成パネル（導線②）**：プリセット（`標準（過剰拒否抑制）`［`s1=1.25 / s2=1.06`、比 `0.85`］/ `日本語自然度`［`0.45`］/ `複合`［`s1=1.25 / s2=1.06`、比 `0.85`］/ `カスタム (.jsonl)...`）を選び、**`⚙ 現在のモデルから自動生成`**（実行中は **`■ 生成を中断`**）でプログレスバーとリアルタイムログを見ながら生成できます。推論（Thinking）対応モデルでは 2 フェーズ（`Phase 1/2: Direct Mode Tap...` → `Phase 2/2: Thinking Mode Tap...` → `Calibrating Rank-2 Subspace...`）で Rank-2 GGUF を生成します。`ArcHitecture-M5`（dGPU）では UI 項目を増やさず既定の `標準（過剰拒否抑制）`（`over_refusal`）または `複合`（`composite`）を選ぶだけで自動的に v4 フルパイプライン（`per-block-v4`・`--rank auto`［Rank-5］・創作 48 対［`composite` は 24 対］＋保護 54 アンカー・`branch_writes`・`--pass2-on-policy`）へ連動し、`Phase 1/2` → `Phase 2/2` → `Pass-1` → `Pass-2: On-Policy Steered Tap...` → `Calibrating Per-Block Hybrid QR v4...` → `Screening branch_writes profiles...` → `Done` を逆戻りなしで単調進捗表示（`0% → 100%`）します。スケール入力欄は 1 つのままで、複数ランク GGUF 選択時は連動した実効値を `Rank-2 Dual-Mode (L8..33, s1=1.25 / s2=1.06)` の形式でリアルタイム表示します。出力は `models\control_vectors\<family>-selfcalib-<preset>.gguf` として別名保存されるため、既存の教師 `.gguf` を無断上書きせず安全に共存・切替できます。
   - **UMA / dGPU 自動最適化 ＆ 安全ロック**：iGPU UMA 環境（Core Ultra 200V / Intel Arc 140V 等）では省メモリ・短時間プロファイル（`--probe-tokens 1 --max-anchors 10 --expert-cache 1024 --tap-chunk-tokens 560 --smoke-max-new 16`、`over_refusal=12` / `ja_natural=12` / `composite=6` 対＋各 `10` アンカー；M5 UMA 縮退時は `--no-pass2-on-policy` の軽量 1 パス保護）を自動選択して、1 回のタップを `<= 90 秒`（2 フェーズのプリセット全体で `<= 180 秒`）・最小空き RAM `>= 3.00 GiB` で完走します（dGPU 環境は非 M5 でフル 64 対＋40 アンカー、M5 `over_refusal` で 48 対＋54 アンカー＋Pass-2 On-Policy）。サーバー稼働中や対象ポート占有時は二重起動を拒否し、中断・異常終了時は Windows Job Object で子プロセスツリーを完全終了して `.part` 一時ファイルを即時削除します。
   - **シンプル設定 ＆ GGUF メタデータ自動連動（全プロファイル・`M5` 対応）**：`models\control_vectors\` 内の GGUF ヘッダを自動検査し、`ArcHitecture-H` / `L` では `2560d`、`ArcHitecture-F` / `F-loop` / `S` では `2048d`、`ArcHitecture-X` では `5120d`、`ArcHitecture-M5` では `3072d`（`calibrate_cvec.py --model-family m5 --preset over_refusal`［自動で v4 `per-block-v4`＋`Pass-2 On-Policy`＋Rank-5＋`branch_writes` へ連動；`--preset creative_v4` は後方互換エイリアスとして維持］および `tools/import_m5_cvec_recipe.py`、外科的 `B08..B36` Rank-1..6・既定推奨スケール `1.00`）を自動選択します。自己校正 GGUF に埋め込まれた `controlvector.recommended_scale` および有効層範囲は自動反映され、シンプル設定のまま `scale` の直接変更も可能です（手動入力した値は常に優先、メタデータを持たない既存教師 GGUF は従来通り `scale=1.0`・`4..44` / `4..36` を維持）。
   - **カスタム GGUF 指定 ＆ 起動前検証**：任意の `.gguf` を参照すると推奨メタデータを自動同期でき、適用強度（`scale`）・適用方式（`project` 直交射影推奨 / `add` 加算）・層方向（`per-layer` 推奨 / `shared`）を明示上書き可能です。起動前に次元数（Qwen3.8: `2560` / Qwen4: `2048`）と層範囲（`1..47` / `1..39`）を自動検証します。
4. **Adaptive Looped（Qwen4 専用・既定 OFF）**：
   - `Qwen4-35B-A3B`（`architec-q4.exe`）で任意の `loop_sidecar.safetensors`（`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`）を有効化します。
   - アダプタファイルを選択し、モード（`auto` 推奨［適応 1〜3 パス＋`commit_p1` 1×KV キャッシュ］/ `fixed (T=3)` / `fixed (T=2)`）を指定します。起動前にアダプタ実在とモデル整合を検証します。

### 2.4 `環境・ビルド` タブ

1. **環境診断・解決パス一覧**：
   - `architec.exe` / `architec-q4.exe` / `architec-vision.exe` / `.venv` / 設定ファイルパス・物理 RAM・コミット上限・CPU ISA・ディスプレイアダプタ／iGPU UMA 自動検出（`user32.lib` の `EnumDisplayDevicesW` のみ使用、**GPU DLL 依存 0 件**）・管理者権限の状態を一覧表示します。
   - Core Ultra 200V（Intel Arc 140V / 130V）等の統合 GPU 環境では、`arc-140v-uma-32gb`（`ArcHitecture-Small`：`qwen4-35b-a3b-iq4-xs` / 32K）推奨プリセットを自動表示します。
   - **`↻ 環境再スキャン`** で再検出、必要に応じて **`🛡 管理者で再起動`** を実行できます。
2. **モデル選択導入（`tools/prepare_model.py` 連携）**：
   - 6 モデル（`ud-iq4-xs` / `iq3-s` / `gyro-m` / `qwen4-35b-a3b` / `qwen4-35b-a3b-iq4-xs` / `m5-nano`）から選択し、**`⬇ モデル導入開始`** で進捗バー付きダウンロード・パック変換・`mmproj` 変換・設定生成を一括実行します（`m5-nano` は `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` を SHA-256 検証付きで直接取得、テキスト専用 `images: false`）。
   - **`導入を中断`** で安全に中断でき、再実行時はダウンロードを再開（レジューム）できます。
3. **ツールチェーン診断・オフラインビルド**：
   - Intel oneAPI `icx`・`cmake`・`ninja` の検出状態を表示します。
   - プリセット（`generic-x86_64-v3` 既定 / `zen5-b70-native`）を選び、必要に応じ **`ビルド完了後に自動でサーバーを起動`** を有効にして **`⚙ オフラインビルド実行`** を押します。

### 2.5 `会話` タブ

- 稼働中サーバーの `GET /v1/conversations` を取得し、保存済み会話セッション（ID・サイズ・更新日時；物理ディレクトリパスは非露出）を一覧表示します。
- **`↻ 更新`** で再取得、対象を選んで **`選択した会話を削除`**（確認ダイアログ付き）で `DELETE /v1/conversations/<id>` を実行します。

## 3. ランチャーのコマンドライン引数（自動化・自己診断）

`architec-launcher.exe` はヘッドレス実行・自己テスト用の CLI 引数にも対応しています：

| フラグ | 機能 |
|---|---|
| `--version` | バージョン（`architec-launcher-1.3.0`）を表示して終了 |
| `--selftest` | ランチャー内蔵の自己テストを実行（終了コード `0` = 合格） |
| `--check-env` | 環境診断・解決パスを出力して終了 |
| `--root <dir>` | ルートディレクトリを上書き指定 |
| `--config <path>` | 起動時に読み込む JSON 設定ファイルを指定 |
| `--headless-build --preset <name> [--build-dir <dir>]` | GUI を開かずオフラインビルドを実行 |
| `--headless-run [--ready-timeout-s N] [--hold-ms N]` | GUI なしでサーバーを起動し `/health` 待機後、指定時間保持して正常終了 |
| `--gui-smoke-ms <ms>` | GUI ウィンドウを起動し `<ms>` ミリ秒後に自動終了（UI スモークテスト用） |
| `--pack`, `--engine`, `--host`, `--port`, `--max-context`, `--memory-profile` | 起動パラメータを CLI から上書き |
| `--lang-guard`, `--cvec-on`, `--cvec-simple`, `--cvec-path`, `--cvec-scale` | ランタイム制御を CLI から上書き |

## 4. トラブルシューティング

- **「ポート使用中」エラー**：起動前に TCP ポート占有を検知しています。別プロセス（既存の `start.bat` 等）を停止するか、ポート番号を変更してください。
- **32 GB RAM でのページファイル警告**：`ArcHitecture-L`（`Gyro-M`）利用時は Windows ページファイルを 32 GB 以上（コミット上限 56 GiB 以上）に設定するか、32 GB RAM でも軽快な `ArcHitecture-F`（`Qwen4-35B-A3B`）をご利用ください。
- **Control Vector 検証エラー**：GGUF の次元数がモデル（Qwen3.8: `2560` / Qwen4: `2048` / `ArcHitecture-X` DeepSeek-V4.1: `5120` / `ArcHitecture-M5` Mistral 5 Nano: `3072`）と一致しているか、層範囲が上限内かを確認してください。
- **ツールチェーン不足**：ソースビルドには Intel oneAPI 2026（`icx`）・CMake 3.24+・Ninja が必要です。ビルド済みバイナリ ZIP を利用すればビルド不要ですぐ起動できます。

関連ドキュメント：[CLI 説明書・コマンドリスト](CLI.ja.md) | [ビルド手順](BUILD.ja.md) | [ベンチマーク結果](BENCHMARKS.ja.md)
