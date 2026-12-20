<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — アーキテクチャ・技術詳細

[English](ARCHITECTURE.md) | **日本語**

本ドキュメントでは、**ArcHitecture-core v1.14.0** の内部アーキテクチャ、実行バイナリ構成、省メモリ／省 VRAM スケーリング機構、ランタイム制御、およびリポジトリ構造を解説します。基本的な使い方や導入手順はトップページの [README.ja.md](../README.ja.md) を参照してください。

## 1. エンジンスイートとバイナリ構成

ArcHitecture-core は **外部ライブラリリンク 0**・**`FetchContent` 0**・**`third_party/` 0**・**外部同梱 DLL 0**・**モデル重み同梱 0**（`.gguf` / `.safetensors` 各 0）の完全自己完結・オフラインビルド構成です。

| バイナリ | 埋め込みバージョン | サイズ目安 | ライセンス | 役割と技術仕様 |
|---|---|---:|---|---|
| `architec.exe` | `architec-core-1.14.0` | 約 28.52 MiB | `LGPL-3.0-or-later`（+ GPLv3 Sec. 7） | 本線 `Qwen3.8-Flash-Next` エンジン（`UD-IQ4_XS` / `IQ3_S` / `Gyro-M`）。SPIR-V 92 個（`13,315,068 B`, `ContractionOff 13/275`）、クリーンビルド約 89.9 秒。 |
| `architec-q4.exe` | `architec-q4-1.12.0` | 約 29.33 MiB | `LGPL-3.0-or-later`（+ GPLv3 Sec. 7） | 専用 `Qwen4-35B-A3B` エンジン（`ArcHitecture-F` / `F-loop` / `S`）。`engine_q4/` 分離構成（SPIR-V 96 個、`ContractionOff 13/275`）、内蔵 MTP・4 並列・Adaptive Looped・3 層 UMA 対応。 |
| `architec-m5.exe` | `architec-m5-1.14.4` | 約 2.1 MiB | `MIT` | 独立 `Mistral 5 Nano Preview`（`95B-A7B MXFP4`・テキスト専用）エンジン。`engine_m5/` ＋ `own/m5/` 分離構成（SPIR-V 5 個、`ContractionOff=0`）、Xe2 XMX DPAS・Doorbell SYCL Command Graph・ゼロコミット `ro_map` パックキャッシュ・`hc_head_read` 重み付け 3-stream タップ＆On-Policy Steered Tap・Rank-1..6 `branch_writes` 外科的ウィンドウ（`B08..B36`）Control Vector v4 射影＆3 段階動作プロファイル（`standard`/`creative`/`reasoning`）対応。 |
| `architec-vision.exe` | `architec-vision-core-1.3.0` | 約 298.0 KiB | `MIT` | 純 CPU マルチモーダル Vision エンコーダ。3 ISA 自動選択（`avx512` / `avxvnni` / `avx2`）、GPU DLL 0、常駐 VRAM 0（Qwen3.8 / Qwen4 両 `mmproj` 対応）。 |
| `architec-launcher.exe` | `architec-launcher-1.3.0` | 約 0.92 MiB | `MIT` | 純 C++20＋Win32 ネイティブ GUI ランチャー。マルチサイズアイコン（`16/32/48/256 px`）内蔵、ライブメトリクス、5 モデル導入、会話管理、起動前 GGUF/アダプタ検証。 |
| `architec-device.exe`, `architec-gguf.exe`, `architec-dequant.exe`, `architec-plan.exe` | — | 約 74〜871 KiB | `LGPL-3.0+` / `MIT` | SYCL/CPU 機能診断、オフライン GGUF ヘッダ検査、逆量子化単体検証、VRAM 配置計画試算用の独立 CLI ツール群。 |

### ホスト CPU ポータビリティ（`generic-x86_64-v3`）
既定ビルド（`generic-x86_64-v3`）は汎用翻訳単位を `x86-64-v3`（`AVX2 + FMA + F16C`）でコンパイルし、AVX-512 命令を専用 5 TU（`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`, `pinned_copy_avx512.cpp`, `vision_kernels_avx512.cpp`）のみへ完全隔離しています。実行時の CPUID/XCR0 判定により **AMD Zen 5 AVX-512 / VNNI / VBMI**・**AVX-VNNI**・**純 AVX2** を自動選択し、`tools/audit_avx512_isa.py`（汎用オブジェクトへの AVX-512 混入 `0 件`）と `44/44` CTest で機械検証しています。

## 2. 各プロファイル・エンジンの内部機構

### 2.1 `ArcHitecture-H`（本線 `Qwen3.8-Flash-Next`：64 GB RAM + 32 GB VRAM）
- 64 GB RAM ＋ Intel Arc Pro B70 / B65（32 GB）環境で、`UD-IQ4_XS`（4 シャード＋同梱 51B Engram `IQ4_NL`、常駐 `9,330` スロット）または `IQ3_S`（`11,513` スロット）を最大 **252K コンテキスト** で稼働させます。
- 独自 SYCL/Xe2 GPU カーネル（GPU 実行時間自作率 `R_all`：32K `97.0%` / 252K `98.3%`）、`HostArenaPager`、動的 `ExpertCache`、投機デコード（`spec=4`）、および `ACZ1` 圧縮による会話 KV チェックポイントを備えます。

### 2.2 `ArcHitecture-L`（32 GB RAM 省 DRAM プロファイル）
- 物理 RAM `<= 40 GiB` のホスト（**Windows ページファイル 32 GB 以上**・コミット上限 56 GiB 以上が必要）では、`architec.exe` が自動的に `memory profile=low-ram-32g`（`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`）を有効化し、`architec-launcher.exe` は既定コンテキストを **128K** に設定します。
- `Gyro-M` パック（`TQ2_T`＋Hadamard＋51B Engram `Q8_0`）との組み合わせにより、VRAM に `18,966` スロットを常駐させたまま 83K コンテキストで **74.01 tok/s**（64 GB 本線比 `90.5%`、最小空き物理 RAM `2.62 GiB`）を達成します。

### 2.3 `ArcHitecture-F`（`Qwen4-35B-A3B` 専用派生エンジン：10 GB〜32 GB VRAM）
`architec-q4.exe` は `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL` Shard 1 ＋単独 `engram-Q8_0.gguf_file`、40 層＝30 GDN＋10 QSA、256 エキスパート / Top-8、`--ple-io direct`、`--kv int8`）専用に設計されています：
- **選択的クリーン分離**: `engine_q4/core/{layer_q4,session_q4,native_head_q4}.cpp` により、本線 `engine/` を **0 行改変** に保ったまま Qwen4 専用のホットパス融合（`D1-2` K/Q norm+RoPE 融合等）を適用しています。
- **連続 VRAM 予算制御（`--vram-budget-mib`）**: **10 GB VRAM / 32 GB RAM**（`--vram-budget-mib 9728`、Intel Arc B570 模擬：MTP ON **100.51 tok/s**、実消費 VRAM `8.46 GiB`、`2,457` スロット、OOM 0）から **12〜24 GB** プリセット（`b580-12gb`, `pro-b50-16gb`, `pro-b60-24gb`）まで単一バイナリでスケールします。極端な低 VRAM 下では `plan_mtp_admission` が自動で MTP を安全無効化します。
- **内蔵 `blk.40 Q5_K` MTP**: 本体 GGUF 内の `blk.40` を直接読み込み（追加ダウンロード不要・VRAM 増分 `+682 MiB`）、EMA 適応ドラフト鎖（`K=2..4`）と Suffix Drafter 協調により B70 で全体 **+50.29%**（**140.57 tok/s**、コード **166.09 tok/s**、長文 8K **181.82 tok/s**）の高速化を実現します。
- **マルチスロット並列（`--batch auto`）**: 全常駐ゼロドアベル並列グラフにより、B70 32 GB（全 `10,240` エキスパート常駐）で **64K 時 4 並列（合計 209.20 tok/s）**・**128K 時 3 並列（合計 211.22 tok/s）** を自動承認します。冷 JIT 時の起動ウォームアップとスロット単位の非 MTP 無停止フォールバックを備えます。

### 2.4 `ArcHitecture-F-loop`（Adaptive Looped Core）
任意の `loop_sidecar.safetensors` アダプタ（`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`）を `--loop-adapter` で指定した場合に有効化されます：
- **3 区間反復構造**: 全 40 層を Prelude `L0..11`・反復 Core `L12..27`（12 GDN＋4 QSA、最大 3 パス）・Coda `L28..39` に分割し、ロード時事前畳み込み済みの 4 ストリーム Entry / Cross-Pass Mixer（`L15, 19, 23, 27`）、コアレス `uint32` BF16 ペア `lowrank_delta`、および単一パス融合 `rms_blend` エピローグを実行します。
- **`commit_p1` 1×KV/GDN キャッシュ**: Pass 1（`pass=0`）のアンカー状態のみを確定させることで、文脈長に対する KV/GDN メモリ成長を **1.00×（32K→128K/252K の追加 KV 増加 `0 MiB`）** に抑え、B70 32 GB 上で 128K 時 `6,698 MiB`・252K 時 `4,944 MiB` の空き VRAM を確保します。
- **動的 `Auto` Gear と MTP 並列検証窓の等価統合**: L27 の 4 ストリーム HC シンドローム閾値（`tau_p1=2.536153`, `tau_p2=2.607781`）に基づく 5 静的 SYCL サブグラフにより、平易なトークンは早期終了しつつ難問の思考ステップに計算量を集中させます（単発 **102.22 tok/s**・4 並列 **138.59 tok/s**・`high` 推論正答率 **50.0%** / 完答正答率 **92.3%**）。アンカー GDN/QSA 復元により MTP 並列検証窓（`W=1..8`）でも 1 トークン逐次デコードと数学的等価性を保ちます。

### 2.5 `ArcHitecture-S`（`ArcHitecture-Small`：Core Ultra 200V / 32 GB UMA 向け 3 層ゼロコピー 1× 経路）
`architec-q4.exe` が `ext_oneapi_is_integrated_gpu` により統合 GPU を自動検出すると（`own/q4/runtime/q4_uma_policy_q4.hpp`、Kill-Switch `ARCHI_UMA_DISABLE=1`、離散 GPU では 100% 非活性）、32 GB LPDDR5X UMA 機（Intel Core Ultra 7 258V / Arc 140V 16 GB）向けの 3 層ゼロページキャッシュ階層を有効化します：
- **Windows WDDM 実効レジデンシ予算制御と自動ポリシー**: Windows WDDM の合計 GPU USM 天井（`total_phys/2 + 1024 MiB`、オーバーライド `ARCHI_UMA_WDDM_CAP_MIB`）と OS 空き物理 RAM `>= 3.0 GiB` の双方を厳守し、SYCL Graph 窓最小化（`--spec 4 --suffix-draft 0 --lookup-chain 0`）、CPU スレッド上限（`--pool-workers 3` による GPU 帯域餓死防止）、および `--pcie-frac 1.00` を自動適用します。
- **L1（`usm_host` Direct I/O 1× スラブ）**: 2 GiB 分割・4 KiB アラインの `usm_host` スラブ（`engine_q4/core/expert_cache_q4.cpp`）へ 4 スレッド `FILE_FLAG_NO_BUFFERING` で `experts.bin` を直接ロードし（`own/q4/memory/q4_uma_direct_loader.hpp`, `2,980–3,006 MB/s`, OS ファイルキャッシュ二重保持 0 B）、ゼロコピースラブ有効時は `trim_ws` を抑止して Standby 退避を防ぎます。
- **L2（WDDM 枠外・有界 Victim/LRU RAM キャッシュ）**: WDDM GPU 上限を消費しない通常プロセス RAM 内に最大 `2,048 MiB`（OS 空き `>= 3.5 GiB` 維持で動的縮小、`ARCHI_UMA_L2_MIB` 調整可）の Victim/LRU キャッシュを保持し、L1 退避エキスパートを即座に保護します。
- **L3（`OVERLAPPED` NVMe Direct I/O ＋ `MapViewOfFile` ゼロ化ラッパー）**: 一括事前引数検証および `CancelIoEx`＋`GetOverlappedResult` 完全ドレインを備えた `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` 並列読込と `UmaDirectPrefillSource` / `UmaDirectDecodeSource` により、本線 `engine/` に 1 行も触れず推論中 WorkingSet 膨張を **`0.00 GiB`** に抑えます。
- **頻度校正 `draft_vocab`（`tools/make_draft_vocab.py` ＋ `--draft-vocab PATH|off`）**: 純 Python 標準ライブラリで GGUF の GPT-2 バイトレベル BPE を逆変換し、特殊トークン・バイト断片・日本語かな/句読点（`5,684/5,684`）・JIS CP932 単漢字（`3,773/3,773`）を 100% 保護した 32K サブセット（`52.5 MiB`, `7.58×` 圧縮）を生成します。GPU `gather_rows` 実行前にホスト側で `O(N)` の範囲・重複検証を行い、無効時は 0-ULP・追加 VRAM 0 B を維持します。

### 2.6 `ArcHitecture-M5`（`Mistral 5 Nano Preview`：`engine_m5/` ＆ `own/m5/`）
`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`（`MXFP4`・40 層・512 エキスパート・隠れ次元 `3072d`・32K コンテキスト・テキスト専用）向けの独立 MIT エンジンです：
- **3 ストリーム Wide Residual ＆ 32 層 GDP 3-Householder**: 3 ストリーム残差結合と 32 層の 3-Householder 直交混合（GDP）を統合実装。
- **8 層 DSA SLM Radix Top-2048 ＋ 32-Head Split-K GQA**: SLM 上の Radix Top-2048 動的スパース注意選択と 32 ヘッド Split-K GQA を採用。
- **Per-Row FP8→BF16 無誤差 Xe2 XMX DPAS**: 密行列トランクを Per-Row FP8 化し、Intel Xe2 XMX DPAS 演算器内で BF16 へ無誤差展開して高速実行。
- **Doorbell SYCL Command Graph**: デコードラウンドを単一の軽量ドアベル投入で実行（全 5 SPIR-V モジュールで `ContractionOff == 0`）。
- **ゼロコミット `ro_map` パックキャッシュ（`m5_v3_fastload.pack`）＆ 2 層エキスパートプロファイル**: 事前パック済みエキスパートをコミット肥大ゼロの読取専用マップで高速展開し（Warm 起動 `14.9〜16.4 s`、容量不足時はダイレクトロードへ安全フォールバック）、Personal 優先または同梱 Factory（`assets/m5-expert-profile-factory.json`）プロファイルにより初回から L1 ヒット率 `90.0%` を達成します。

## 3. 任意のランタイム制御（OFF 時オーバーヘッド 0）

すべてのランタイム制御は **既定 OFF** であり、無効時は **0-ULP 完全一致** および **追加常駐 VRAM `0 B`** を保証します：

- **日本語 Language Guard（`--lang-guard auto|ja`、Kill-Switch `ARCHI_LANG_GUARD=0`）**: JIS X 0213:2004 文字集合・コードブロック・引用符を保護しつつ、外国語プロンプトでは自動解除します（27/27 検証済み）。`architec-q4.exe` では Layer 0 の 328 字部首正規化（`own/serve/radical_fold.py`）・Jinja 思考分離・30.3 KiB USM 文脈連動ソフト減算（追加 VRAM `0 MiB`）を組み合わせ、日本語 300 問の混入率を `50.33%` から `1.67%`（ベースライン純異言語 `0/300`）へ低減します。
- **Top-$n\sigma$ サンプリング（`--top-nsigma <n>` / `ARCHI_TOP_NSIGMA`、Q4 専用）**: 生ロジット母標準偏差カーネル（追加 VRAM `0 B`、MTP・マルチスロット同期）により $M' - n\sigma_{\text{raw}}$ 未満の裾候補を切り捨てます。高温思考（`T=1.0`）時は `1.2` を推奨します。
- **Runtime Control Vector（`--cvec-enabled on|off`、Kill-Switch `ARCHI_CVEC_ENABLE=0`）**: 利用者用意の `.gguf` ベクトル（Qwen3.8: `[2560]` / 推奨 `4..44` 層、Qwen4: `[2048]` / 推奨 `4..36` 層）を用い、直交射影（`project`）または加算（`add`）でリクエスト別 `cvec_scale` を連続制御します（`--batch auto` 時はスロット間で完全分離）。単一ベースモデルから Dual-Mode（Direct / Thinking）Rank-2 自己校正 GGUF（`direction.<L>` ＋ 任意 `direction2.<L>`、因果中盤層限定・モード別無害平均引き・Gram-Schmidt 能力保護）を生成できます。Rank-2 は単一パス融合 SYCL 直交射影 `h' = h - s1(h·u1)u1 - s2(h·u2)u2` で実行され、スケールはホストマップ USM の固定アドレスに置かれるため動的変更でも SYCL Command Graph の再録画は `0` 回、Rank-1 GGUF とは `0-ULP` の後方互換です。

## 4. リポジトリディレクトリ構成

- `own/`: MIT 自作層。SYCL/Xe2 GPU カーネル、`x86-64-v3` / Zen 5 CPU カーネル、`HostArenaPager`、省 RAM 自動プロファイル、`ExpertCache`、Prefill/Decode ランタイム、投機デコード、Language Guard、Control Vector、純 Win32 GUI ランチャー（`own/launcher/`）、GGUF リーダ/逆量子化、`ACZ1` コーデック、および `:8080` API サーバー（`own/serve/`）。仕様固定の量子化定数表のみ `own/kernels/iq_ggml_grids_mit.hpp`（ggml 由来 MIT、データ定義のみ）へ隔離しています。
- `include/archi/` ＆ `engine/`: `architec.exe`・`architec-vision.exe`・`architec-launcher.exe` および補助 CLI バイナリのインターフェースと翻訳単位。
- `include_q4/`, `own/q4/`, `engine_q4/`: `Qwen4-35B-A3B`（`architec-q4.exe`）専用オーバーレイ（ソースツリー内の `docs/Q4_ISOLATION_INVENTORY.md` 参照）。
- `assets/`: 100% 自作 MIT のベクターアイコンマスター（`icon_master.svg`, `favicon.svg`）。
- `docs/`: 日英ユーザーガイド、CLI リファレンス、ビルド手順、実測ベンチマーク、技術詳細ドキュメント。
- `tests/`: 自己完結型 C++/SYCL（CTest `44` 件）および Python（`pytest` `135` 件以上）テストスイート。
- `tools/`: 20 ゲート準拠・ISA 監査（`audit_zero_deps.py`, `audit_avx512_isa.py`）、モデル変換・導入（`build_pack.py`, `prepare_model.py`）、頻度校正 `draft_vocab` 生成（`make_draft_vocab.py`）、決定論 `.ico` 生成（`generate_launcher_icon.py`）、再現可能リリース梱包（`package_release.py`）。

関連ドキュメント：[README.ja.md](../README.ja.md) | [GUI 説明書](GUI.ja.md) | [CLI 説明書・コマンドリスト](CLI.ja.md) | [ビルド手順](BUILD.ja.md) | [ベンチマーク結果](BENCHMARKS.ja.md)
