<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ArcHitecture-core — アーキテクチャ・技術詳細（v1.20.0）

[English](ARCHITECTURE.md) | **日本語**

本ドキュメントでは、**ArcHitecture-core v1.20.0** の内部アーキテクチャ、全 13 バイナリ構成、全 5 推論エンジン共通の `EvictionGuard`・Zero-Scratch XMX Prefill・実測サイクル比マルチギア／3 プロファイル適応窓、258V 32 GB UMA デュアル主力（`S` ＋ `MG`）省メモリ／4 層安全ガード機構、`ArcHitecture-X` Phase XT-10/XT-11（Zero-VRAM-Steal DSpark・Job Object Full-L2 安全ガード・日本語/RRF ハイブリッド `STRP v1`・インライン思考予算閉鎖・無損失 `auto` Draft Temp-Scale ＆ フルネイティブ `Q4_K` カーネル）、ランタイム制御、およびリポジトリ構造を解説します。基本的な使い方や導入手順はトップページの [README.ja.md](../README.ja.md) を参照してください。

## 1. エンジンスイートと全 13 バイナリ構成

ArcHitecture-core は **外部ライブラリリンク 0**・**`FetchContent` 0**・**`third_party/` 0**・**外部同梱 DLL 0**・**`dxgi.lib` 静的リンク 0**（動的ロードのみ）・**モデル重み同梱 0**（`.gguf` / `.safetensors` 各 0）の完全自己完結・オフラインビルド構成です。

| バイナリ | 埋め込みバージョン | サイズ目安 | ライセンス | 役割と技術仕様 |
|---|---|---:|---|---|
| `architec.exe` | `architec-core-1.14.0` | 約 28.86 MiB | `LGPL-3.0-or-later`（+ GPLv3 Sec. 7） | 本線 `Qwen3.8-Flash-Next` エンジン（`ArcHitecture-H` / `N` / `L`）。SPIR-V 92 個（`13,358,940 B`）、`partial_resident_cold` MTP 適応窓ヒステリシス（加重 `+33.60%`）、`EvictionGuard`、Control Vector v4 対応。 |
| `architec-q4.exe` | `architec-q4-1.12.0` | 約 29.74 MiB | `LGPL-3.0-or-later`（+ GPLv3 Sec. 7） | 専用 `Qwen4-35B-A3B` エンジン（`ArcHitecture-F` / `F-loop` / `S`）。`engine_q4/` 分離構成（SPIR-V 96 個、`13,458,524 B`）、動的 DXGI 共有 GPU 上限検出＋4 層 UMA RAM 安全ガード＋3 プロファイル適応窓（`uma_all_resident` / `dgpu_all_resident` / `partial_resident_cold`）、Direct-I/O `blk.40` MTP、4 並列、Adaptive Looped、`EvictionGuard` 対応。 |
| `architec-ds4.exe` | `architec-ds4-1.20.0` | 約 6.98 MiB | `MIT` | 独立 3 階層 `DeepSeek-V4.1-Flash-1214`（748B `UD-IQ1_S + MXFP8` Dual-NVMe）エンジン（`ArcHitecture-X`）。SPIR-V 9 個（`4,049,372 B`, `477` エントリ, `CO=0`, `NC=0`, `ocloc bmg` 全 `962` カーネルスピル `0 B`）、Phase XT-11 数学的無損失 `--dspark-draft-temp-scale auto`（既定 ON）・フルネイティブ `Q4_K` (`ggml_type == 12`) カーネル群＆非破壊 `--dense-bin`/`--dense-index` 上書き＋ Phase XT-10 Zero-VRAM-Steal DSpark（`L1 +464` 枠）・Win32 Job Object Full-L2 ガード・ゼロ誤差 FP32 `1-SG WG=16 RPerSg=2` ＆ Fused Gate+Up+SwiGLU・4-Gear コールド回復・再 Prefill ゼロ Inline Thinking Budget Close・`5120d` CVec・`EvictionGuard` 対応。 |
| `architec-m5.exe` | `architec-m5-1.17.0` | 約 2.68 MiB | `MIT` | 独立 `Mistral 5 Nano Preview`（`95B-A7B MXFP4`・テキスト専用）エンジン（`ArcHitecture-M5`）。SPIR-V 6 個（`1,270,156 B`, `CO=0`, スピル `0 B`）、Phase M5-XT ゼロ重みスクラッチ FP8 XMX Prefill（`w_bf16=0 B`）・受理限定 `dynamic_l1`・`1-SG WG=16 RPerSg=2` Verify・B70 校正 4-Gear ヒステリシス・Hybrid `blk.40` MTP-3・`3072d` ControlVector v4・`EvictionGuard` 対応。 |
| `architec-mg.exe` | `architec-mg-1.16.4` | 約 4.17 MiB | `MIT` | 独立 `Meta Muse Glimmer 1.5`（`30B` Dense 52 層＋内蔵 BF16 `ViT-G/14` Vision＋`DFlash-2`）エンジン（`ArcHitecture-MG`）。SPIR-V 7/10 個（`2.41〜2.81 MB`, `CO=0`, スピル `0 B`）、純 MIT GSQ-RCO 全 15 量子化型・SLM コードブック＆ゼロバンク衝突 `KC=128 GRF-128` XMX・DFlash `Q6_K` XMX 4-Gear・258V UMA 部分 `MapViewOfFile`（`-9.2 GiB`）＆オンデマンド Vision（解放後 VRAM `0 B`）・`6656d` Dual-Mode Zero-Regraph CVec・`EvictionGuard` 対応。 |
| `architec-vision.exe` | `architec-vision-core-1.3.0` | 約 298.0 KiB | `MIT` | 純 CPU マルチモーダル Vision エンコーダ（Qwen3.8 / Qwen4 両 `mmproj` 対応）。3 ISA 自動選択（`avx512` / `avxvnni` / `avx2`）、GPU DLL 0、常駐 VRAM 0。 |
| `architec-ds4-vision.exe` | `architec-ds4-vision-1.12.0` | 約 331.0 KiB | `MIT` | `ArcHitecture-X` 専用純 CPU `DeepSeek-ViT` マルチモーダル画像エンコーダ（`Q8_0` 重み × `FP32` 活性、常駐 VRAM `0 B`）。 |
| `architec-ds4-quant.exe` | `architec-ds4-quant-1.20.0` | 約 285.5 KiB | `MIT` | `ArcHitecture-X` 専用純 CPU 高 SNR `Q4_K` 量子化器・DSpark 出力段自己蒸留ソルバ（`--calib-dspark-head`）＆変換補助ツール（GPU DLL 0）。 |
| `architec-launcher.exe` | `architec-launcher-1.3.0` | 約 1.46 MiB | `MIT` | 純 C++20＋Win32 ネイティブ GUI ランチャー（全 7 初期プロファイル `X/H/N/M5/L/S/MG`、258V デュアル主力診断＆DXGI `Shared GPU Cap` 表示、UMA `GSQ-RCO-IQ3_XXS` 自動優先、5120d/6656d/3072d/2560d/2048d CVec 較正、GPU DLL 0）。 |
| `architec-device.exe`, `architec-gguf.exe`, `architec-dequant.exe`, `architec-plan.exe` | — | 約 74〜871 KiB | `LGPL-3.0+` / `MIT` | SYCL/CPU 機能診断、オフライン GGUF ヘッダ検査、逆量子化単体検証、VRAM 配置計画試算用の独立 CLI ツール群（計 4 個）。 |

### ホスト CPU ポータビリティ（`generic-x86_64-v3`）
既定ビルド（`generic-x86_64-v3`）は汎用翻訳単位を `x86-64-v3`（`AVX2 + FMA + F16C`）でコンパイルし、AVX-512 命令を許可リスト 7 TU（`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`, `pinned_copy_avx512.cpp`, `vision_kernels_avx512.cpp`, `ds4_iq1s_avx512.cpp`, `m5_mxfp4_avx512.cpp`）のみへ完全隔離しています。実行時の CPUID/XCR0 判定により **AMD Zen 5 AVX-512 / VNNI / VBMI**・**AVX-VNNI**・**純 AVX2** を自動選択し、`tools/audit_avx512_isa.py`（汎用オブジェクトへの AVX-512 混入 `0 件`）と `69/69 × 2`（既定・`ARCHI_FORCE_AVX2=1`）CTest で機械検証しています。

## 2. 各プロファイル・エンジンの内部機構

### 2.1 `ArcHitecture-H`（本線 `Qwen3.8-Flash-Next`：64 GB RAM + 32 GB VRAM）
- 64 GB RAM ＋ Intel Arc Pro B70 / B65（32 GB）環境で、`UD-IQ4_XS`（4 シャード＋同梱 51B Engram `IQ4_NL`、常駐 `9,330〜9,355` スロット）または `IQ3_S`（`11,513` スロット）を最大 **252K コンテキスト** で稼働させます。
- 独自 SYCL/Xe2 GPU カーネル（GPU 実行時間自作率 `R_all`：32K `97.0%` / 252K `98.3%`）、`HostArenaPager`、動的 `ExpertCache`、**`partial_resident_cold` MTP 適応窓ヒステリシス**（`--mtp-adaptive-window auto`：低確信ドラフトによる無駄なコールドエキスパート読み出しを抑止し、B70 加重速度を `60.54 → 80.88 tok/s [+33.60%]` へ引き上げ、CPU コールド待ち占有率を `49% → 30%` へ低減；MTP-OFF 時は 0-ULP 完全一致）、および `ACZ1` 圧縮会話 KV チェックポイントを備えます。

### 2.2 `ArcHitecture-L`（32 GB RAM 省 DRAM プロファイル）
- 物理 RAM `<= 40 GiB` のホスト（**Windows ページファイル 32 GB 以上**・コミット上限 56 GiB 以上が必要）では、`architec.exe` が自動的に `memory profile=low-ram-32g`（`pin_budget_gib=0.0`, `os_headroom_gib=6.5`, `trim_ws=true`）を有効化し、`architec-launcher.exe` は既定コンテキストを **128K** に設定します。
- `Gyro-M` パック（`TQ2_T`＋Hadamard＋51B Engram `Q8_0`）との組み合わせにより、VRAM に `18,966` スロットを常駐させたまま 83K コンテキストで **74.01 tok/s**（64 GB 本線比 `90.5%`）を達成します。

### 2.3 `ArcHitecture-F`（`Qwen4-35B-A3B` 専用派生エンジン：10 GB〜32 GB VRAM）
`architec-q4.exe` は `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL` Shard 1 ＋単独 `engram-Q8_0.gguf_file`、40 層＝30 GDN＋10 QSA、256 エキスパート / Top-8、`--ple-io direct`、`--kv int8`）専用に設計されています：
- **選択的クリーン分離**: `engine_q4/core/{layer_q4,session_q4,native_head_q4}.cpp` により、本線 `engine/` を **0 行改変** に保ったまま Qwen4 専用のホットパス融合（`D1-2` K/Q norm+RoPE 融合等）を適用しています。
- **連続 VRAM 予算制御（`--vram-budget-mib`）**: **10 GB VRAM / 32 GB RAM**（Intel Arc B570 模擬：MTP ON **100.51 tok/s**、`2,457` 枠）から **12〜24 GB** プリセットまで単一バイナリでスケールします。
- **Direct-I/O ダブルバッファ内蔵 `blk.40 Q5_K` MTP ＆ `dgpu_all_resident` 適応窓**: 非バッファ読込により `blk.40` MTP ロード時間を `0.42 s → 0.16〜0.20 s` へ短縮。全 `10,240` 枠常駐の離散 GPU では **`dgpu_all_resident`** 適応窓（低信頼早期打切りヒステリシス）を `Auto` 既定で自動発火し、B70 加重 **142.05 tok/s**（4 並列 64K **209.20 tok/s**、3 並列 128K **211.22 tok/s**）を達成します。

### 2.4 `ArcHitecture-F-loop`（Adaptive Looped Core）
任意の `loop_sidecar.safetensors` アダプタ（`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`）を `--loop-adapter` で指定した場合に有効化されます：
- **3 区間反復構造 ＆ `commit_p1` 1×KV/GDN キャッシュ**: 全 40 層を Prelude `L0..11`・反復 Core `L12..27`（最大 3 パス）・Coda `L28..39` に分割し、Pass 1（`pass=0`）アンカーのみを確定させることで 32K→128K/252K の追加 KV 増分を **`0 MiB`** に抑えます。
- **動的 `Auto` Gear ＆ Control Vector `loop_pass == 0` 保護**: L27 シンドローム閾値（`tau_p1=2.536153`, `tau_p2=2.607781`）による 5 静的サブグラフで単発 **102.22 tok/s**・4 並列 **138.59 tok/s**・`high` 推論完答正答率 **92.3%** を達成し、Control Vector v4 適用時も `loop_pass == 0` のみへ整合適用します。

### 2.5 `ArcHitecture-S`（`ArcHitecture-Small`：Core Ultra 200V / 32 GB UMA 動的 DXGI 全常駐 ＆ 4 層 RAM 安全ガード）
`architec-q4.exe` が統合 GPU（Intel Core Ultra 7 258V / Arc 140V 32 GB UMA 等）を自動検出すると（`own/q4/runtime/q4_uma_policy_q4.hpp`, Kill-Switch `ARCHI_UMA_DISABLE=1`）、手動環境変数ゼロで以下を自律構成します：
- **動的 DXGI 共有 GPU 上限プローブ（`static_dxgi == False`）＆ 自動 `ARCHI_HC_Q8`**: `LoadLibraryW(L"dxgi.dll")` 動的ロードにより Windows の共有 GPU メモリ上限（既定 18 GB 枠 vs Intel グラフィックスセンター 24 GB 拡張枠）を `LOCAL` / `NON_LOCAL` 両セグメントから自動検出し、UMA 時は `ARCHI_HC_Q8` を自動有効化して BF16 HC 射影 **`0.62 GiB`** をキャッシュ枠へ還元します。
- **24 GB 拡張枠 全常駐 `exec_res_` ＆ `uma_all_resident` 適応窓**: キャッシュ確保直前に厳格な物理空き RAM 余裕（`16.25 GiB + mtp_bind + 3,072 MiB`）を満たす場合、全 `10,240/10,240` エキスパートを `usm_host` スラブへ全常駐させ、L2 キャッシュ・非同期 L1 ホットスワップを自動停止して単一ゼロドアベル SYCL グラフ `exec_res_[T]` と **`uma_all_resident`** 適応窓を起動します（258V 実測 **`22.50 tok/s`**, `off` 比 `+14.97%`）。
- **4 層 UMA RAM 安全ガード（仮想メモリ溢れ・フリーズ 0 件）**:
  1. **Layer 1（部分常駐フォールバック保護）**: 部分常駐（segmented グラフ）時は `graph_reserve(W=4)` を `3,072 MiB` へ拡張し、24 GB DXGI 上限を流用せず安全な従来上限（`total_phys/2 + 1024 MiB = 17,163 MiB`）でキャップ。
  2. **Layer 2（全常駐解禁の厳格マージン）**: 物理空き RAM 不足時は自動的に部分常駐へ安全縮退（`7,025〜7,413` 枠, `17.47〜18.48 tok/s`、`v1.17.0` 既定 `8.17 tok/s` 比 `+114%〜+126%`）し、必要空き RAM 目安を 1 行ログで提示。
  3. **Layer 3（3 段階ランタイム RAM ガード）**: 起動時 `avail_phys < 3.0 GiB` で安全停止、新規 `T > 1` グラフ録画前 `< 2.0 GiB` で窓幅縮退、デコード中 `< 1.5 GiB` で L2 即時解放・`< 768 MiB` で `finish="oom_guard"` 安全中断（258V 連続負荷実測：最小 `avail_phys >= 3.11 GiB`・フリーズ 0）。
  4. **L1/L2/L3 ゼロコピー 1× 階層 ＆ 頻度校正 `draft_vocab`**: `FILE_FLAG_NO_BUFFERING` Direct I/O スラブ・WDDM 枠外 L2 Victim/LRU・32K `draft_vocab`（`52.5 MiB`）により WorkingSet 膨張 `0.00 GiB` を維持します。

### 2.6 `ArcHitecture-M5`（`Mistral 5 Nano Preview`：`engine_m5/` ＆ `own/m5/` / Phase M5-XT）
`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`（`MXFP4`・40 層・512 エキスパート・`3072d`・32K 推奨・最大 262K 構造対応・テキスト専用）向けの独立 MIT エンジン（`architec-m5-1.17.0`）：
- **Zero-Weight-Scratch On-the-Fly Per-Row FP8 XMX Prefill（`w_bf16 == 0 B`）**: 従来の BF16 重みスクラッチ（`4 MiB`）と分割ストリップ実行を廃止し、`Fp8RowOnTheFlyXmxGemmKernel`（合体 `uint4`＋純 ALU FP8→BF16＋ゼロバンク衝突 `LDN=WN+8`＋ピンポン `slm_w` エピローグ）へ単一融合。Prefill `+4.0%〜+5.5%`・`kl16 = 0.000000`（Top-1 完全一致）・L1 枠 `8,038` ＆ `VRAM_free +31 MiB` を達成。
- **受理限定 `dynamic_l1` ＆ `1-SG WG=16 RPerSg=2` Verify GEMV**: 投機検証で実際にコミットされたトークン分のみをルーティング統計へ反映し、0-ULP 一致の `Fp8RowGemvMultiRowKernel<NC, 2>`（`W=2..5`）を既定化。
- **B70 実測校正 4-Gear 非対称ヒステリシス（`--m5-gear-policy dynamic|legacy`）**: `W=3 → W=4` の Cold MoE 崖を回避する累積生存確率 $q_{\text{cum}}$ ゲート＋高 Cold ペナルティ＋LOOK 5-gram クールダウン上書きにより、8 条件平均 **`66.00 tok/s`（`+11.80%` vs `legacy`, `1.96×` vs `OFF`）**、`ja_prose` **`82.32 tok/s`**、Creative `T=0.85` CVec v4 ON **`74.12 tok/s`**、Greedy **`52/52`（`100%`）0-mismatch** を達成。
- **Hybrid `blk.40` MTP-3 ＋ ゼロコミット `ro_map` パックキャッシュ ＋ `EvictionGuard`**: Warm 起動 `14.9〜16.4 s`・Factory プロファイル L1 ヒット率 `90.0%`・`--serve` 起動時 Graph Prewarm により初回 TTFT `0.26〜0.30 s` を実現。

### 2.7 `ArcHitecture-MG`（`Meta Muse Glimmer 1.5` 30B Dense：`engine_mg/` ＆ `own/mg/` / Phase MG-6 & MG-6.1）
`Meta Muse Glimmer 1.5`（30B Dense・52 層＝39 Local SWA `W=2048`＋13 Global NoPE・`6656d`・GQA `16:1`＋内蔵 50 層 BF16 `ViT-G/14` Vision＋5 層非因果 Block-Diffusion `DFlash-2`）向けの独立 MIT エンジン（`architec-mg-1.16.4`）：
- **純 MIT GSQ-RCO 全 15 量子化型 ＆ ゼロバンク衝突 `KC=128 GRF-128` XMX**: `Q8_0, Q2_K, Q3_K, Q4_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_0` の全 15 型を `MgCodebookTraits`（SLM コードブックプリロード＋レジスタ SWAR `bitselect`＋2 命令 `popcount` パリティ ALU）とゼロバンク衝突 `KC=128 GRF-128` 黄金 3 階建て XMX でゼロスクラッチ実行（`d_bf16_scratch_ == 0 B`、`ocloc` スピル `bmg/lnl 0 B`、SPIR-V `-74.3%`）。
- **VNNI INT8 XMX ＆ `DFlash-2` `K=15/M=16` 4-Gear（`Q6_K` XMX 統合）**: `UD-Q4_K_XL`（B70）では `2D M-Split Shared-B SGM=2 HALF128` により Pure Algorithm Code **`169.03 tok/s`**（`k15` `176.01`, `5.59×`）・Tool JSON **`97.11 tok/s`**・4K Prefill **`1,175.35 tok/s`**（`C=1024`）・空き VRAM **`11,303 MiB`** を達成。DFlash `Q4_K` 内の 4 つの `Q6_K` テンソルも Zero-Scratch XMX へ統合し、`GSQ-RCO-IQ3_XXS` で B70 W2 **`79.21 tok/s`**（`+108.4%`）・W1 **`44.67 tok/s`**（`+100.5%`）、258V PL1 17W W2 **`17.83 tok/s`**（`+83.1%`）・4K Prefill **`51.80 tok/s`**（`+142.1%`）を達成。
- **258V 32 GB UMA 部分 `MapViewOfFile` ＆ オンデマンド Vision**: UMA 検出時は GGUF 全ファイル常駐を解除し、64 KiB アラインの `token_embd` のみ部分再マップ（`2.50 GiB`, DFlash マップ `0 B`）することで WorkingSet を **`11.791 GiB`（`-9.2 GiB` 削減）** へ圧縮。Vision（`--mmproj`）は画像入力時のみオンデマンド展開して推論終了後に VRAM を **`0 B`** へ即時解放するため、258V 上で `ArcHitecture-S` と並ぶ **デュアル主力（高速テキスト `S` ⇄ マルチモーダル 30B Dense `MG`）** として稼働します。
- **`6656d` Dual-Mode Zero-Regraph Control Vector**: `strict_guard`（`additive_rms`, `L20..42`, `s=0.35`）と `creative`（`project_orth`, `L08..46`, `s=1.00`）の 4 プロファイル動的切替を SYCL Command Graph 再録画 **`0 回`** で実行します。

### 2.8 `ArcHitecture-X`（`DeepSeek-V4.1-Flash-1214` 748B：`engine_ds4/` ＆ `own/ds4/` / Phase XT-10 ＆ XT-11）
748B MoE（`UD-IQ1_S` P320 + `MXFP8` + Engram + Compact DSpark・Dual-NVMe 3 階層・64 GB RAM + B70 32 GB）向けの独立 MIT エンジン（`architec-ds4-1.20.0`）：
- **数学的無損失 `T>0` Draft Proposal Sharpening 既定 ON（XT-11A）＆ フルネイティブ `Q4_K` カーネル内蔵（XT-11C）**: `--dspark-draft-temp-scale auto`（`T<=0.15 -> 1.0`, `0.15..0.40` 線形補間, `T>=0.40 -> 0.65`）を既定 ON とし、検証分布の不偏性を保ったまま（`TV=0.00193 < 0.006`, `T=0.0` 実効 `1.0`）実運用チャット速度を引き上げます（`JA4 T=0.6 +15.9%` / `eval_cpp +11.0%` / `eval_json +5.6%`）。さらに `ggml_type == 12` (`Q4_K`) の Verify / Decode / On-the-Fly XMX Prefill カーネル群（`ocloc bmg 962/962 0 B` スピル）および非破壊 `--dense-bin` / `--dense-index` 上書きを内蔵しつつ、既定構成は原本 `dense.bin` と原本 `dspark` を無改変維持します。
- **Zero-VRAM-Steal DSpark（Active-Only VRAM DMA Staging）＆ Win32 Job Object Full-L2 ガード（XT-10A）**: 3 層 DSpark の Routed Experts（`3.26 GiB`）を 64 B 整列 Pinned Host USM へ配置し、各層で選択された活性 Top-3 のみを約 `140 MiB` の VRAM ステージング領域へ DMA 転送することで `3.13 GiB` の VRAM を Target L1 へ還元（`2,659 → 3,123` スロット、**`+464` 枠**、`draft 13.23 ms/r`）。さらに Win32 `QueryInformationJobObject`＋`GetProcessMemoryInfo` で Job Object コミット残量を動的検出し、超過分の L2 スラブを `0 B` コミットの `PAGE_READONLY` ファイルマップへ自動退避することで、`50 GiB` Job Object 下でも **`37.50 GiB` Full L2（`5,356` 枠、L1+L2=`66.2%` 常駐）＋ Engram `512 MiB`** が OOM ゼロ（空き RAM `>= 6.18 GiB`）で安定起動します。
- **日本語／RRF ハイブリッド `STRP v1` ＆ コールド L1 回復 4-Gear（XT-10B / XT-10C）**: `tools/calibrate_ds4_ja_profile.py` によるクリーン 24 課題較正＋`expert-profile-init.bin` との RRF ハイブリッドブレンド（自動探索順 `learned → ja-v1 → init`）、Gear 1 受理経路 L1 昇格解禁（`demoted_l1_guard = (gear_ == 0u)`）、および `Ds4TreeGearController` の未観測ギア Staleness 減衰＋周期的 Gear `1 → 2` Warm Probe により、初期コールド L1 汚染からの高速回復を実現します（Gear 1 `M <= 4` Lean Mini-Tree は `--gear1-minitree 1` オプトイン Kill-Switch 温存）。
- **ゼロ誤差 FP32 `1-SG WG=16 RPerSg=2` ＆ Fused Gate+Up+SwiGLU（XT-10D）**: Zero-Scratch XMX Prefill（`-172 MiB`）に加え、Verify 向けに `Ds4VerifyFp32Sg16R2ZeroBarrierKernel`（`RPerSg=2`, X キャッシュ読込半減）および `Ds4FusedGateUpSwigluFp32Sg16ZeroBarrierKernel`（`M=2..8, N >= 1024`, 厳密 P0-4 SwiGLU）を導入（`ocloc bmg` 全 878 カーネルスピル `0 B`、Greedy **`640/640` 100% 完全一致**）。
- **再 Prefill ゼロ Inline Thinking Budget Close ＆ `5120d` CVec / 純 CPU Vision（XT-10E）**: 単一デコードループ内で `<think>` トークン予算到達時に `think_close_ids`（`\n</think>\n\n`）を強制注入して本文生成へ無停止遷移（Thinking ON 512 tok `4/4` 全閉鎖＆日本語完走）。Win32 GUI からの `5120d` 自己校正と `architec-ds4-vision.exe`（VRAM `0 B`）を統合。

## 3. 全 5 推論エンジン共通の安全基盤・API 契約・任意ランタイム制御

### 3.1 全 5 推論エンジン統一 `EvictionGuard`（B70 アイドル VRAM 退避防衛）
`own/runtime/eviction_guard_b70.hpp` を全 5 推論エンジン（`architec.exe`, `architec-q4.exe`, `architec-ds4.exe`, `architec-m5.exe`, `architec-mg.exe`）へ統一統合しています：
- **コンソール QuickEdit 防止**（`disable_console_quick_edit()`）による出力ハング遮断。
- **Stage 1 WorkingSet クリーン・トリム**＋ `64 B` GPU タッチバッファによる Windows WDDM アイドル退避（60 秒問題）防衛。
- **Trigger 2 ロックフリー 5 秒デッドマン監視（`0xE000004D`）**によるハング検知・即時 VRAM 返却。

### 3.2 OpenAI 互換 API 契約（`role: "developer"` 対応）
`own/serve/` は OpenAI 標準の `role: "developer"` メッセージを全系統（`DeepSeek-V4.1` コーデック・ChatML・Qwen3.8 / Qwen4・Mistral 5・Muse Glimmer 1.5）で正規システム命令へ安全にマッピングし、最新コーディングエージェントや OpenAI SDK とそのまま連携できます。

### 3.3 任意のランタイム制御（OFF 時オーバーヘッド 0・0-ULP 一致）
- **日本語 Language Guard v2（`--lang-guard auto|ja|ja-hard`, Kill-Switch `ARCHI_LANG_GUARD=0`）**: JIS X 0213:2004 保護・話題言及誤解除 `0/30`・`<think>` 内 Think-Lite `0.5x`・外国語自動解除 `27/27`。
- **Top-$n\sigma$ サンプリング（`--top-nsigma <n>` / `ARCHI_TOP_NSIGMA`, Q4 専用）**: 追加 VRAM `0 B`、高温思考時 `1.2` 推奨。
- **Runtime Control Vector v2 / v4（`--cvec-enabled on|off`, Kill-Switch `ARCHI_CVEC_ENABLE=0`）**: Qwen3.8 (`2560d`), Qwen4 (`2048d`), `ArcHitecture-X` (`5120d`), `ArcHitecture-M5` (`3072d` v4 Rank-1..6 `branch_writes`), `ArcHitecture-MG` (`6656d` Dual-Mode Zero-Regraph) に対応し、すべて動的スケール変更時の SYCL Command Graph 再録画 `0 回` を保証します。

## 4. リポジトリディレクトリ構成

- `own/`: MIT 自作層。SYCL/Xe2 GPU カーネル、`x86-64-v3` / Zen 5 CPU カーネル、`HostArenaPager`、`EvictionGuard`（`own/runtime/eviction_guard_b70.hpp`）、`ExpertCache`、純 Win32 GUI ランチャー（`own/launcher/`）、`:8080` OpenAI API サーバー（`own/serve/`）、および独立エンジン補助層（`own/q4/`, `own/ds4/`, `own/m5/`, `own/mg/`, `own/vision/`）。仕様固定の量子化定数表のみ `own/kernels/iq_ggml_grids_mit.hpp`（ggml 由来 MIT、データ定義のみ）へ隔離。
- `include/archi/` ＆ `engine/`: 本線 `architec.exe`・`architec-vision.exe`・補助 CLI のインターフェースと翻訳単位。
- `include_q4/`, `engine_q4/`: `Qwen4-35B-A3B`（`architec-q4.exe`）専用分離オーバーレイ（`docs/Q4_ISOLATION_INVENTORY.md` 参照）。
- `engine_ds4/`, `engine_m5/`, `include_mg/`, `engine_mg/`: 独立 MIT 推論エンジン群（`architec-ds4.exe`, `architec-m5.exe`, `architec-mg.exe`）。
- `config/`: 個人パスを含まない規範設定テンプレート 6 種（`architec.example.json`, `architec-x.example.json`, `architec-m5.example.json`, `architec-mg.example.json`, `architec-258v-s-24gb.example.json`, `architec-258v-mg-iq3xxs.example.json`）。
- `assets/`: 自作 MIT ベクターアイコンマスター（`icon_master.svg`, `favicon.svg`）および `m5-expert-profile-factory.json`。
- `docs/`: 日英ユーザーガイド、CLI リファレンス、ビルド手順、実測ベンチマーク（`v1.20.0`）、技術詳細ドキュメント、AI エージェント最適化マニュアル。
- `tests/`: 自己完結型 C++/SYCL（CTest `69` ターゲット）および Python（`pytest` `581` 件以上）テストスイート。
- `tools/`: 20 ゲート準拠・ISA 監査（`audit_zero_deps.py`, `audit_avx512_isa.py`）、モデル導入（`prepare_model.py`, `build_pack.py`）、`ArcHitecture-X` 日本語／RRF `STRP v1` 較正・オプトイン DSpark/Dense 量子化ツール（`calibrate_ds4_ja_profile.py`, `calibrate_ds4_dspark_ja_head.py`, `ds4_quantize_dense_trunk.py`）、Control Vector 自己校正・検査（`calibrate_cvec.py`, `calibrate_mg_cvec.py`, `import_m5_cvec_recipe.py`, `import_mg_cvec_recipe.py`, `inspect_mg_gguf.py`）、`draft_vocab` 生成（`make_draft_vocab.py`）、再現可能リリース梱包（`package_release.py`）。

関連ドキュメント：[README.ja.md](../README.ja.md) | [GUI 説明書](GUI.ja.md) | [CLI 説明書・コマンドリスト](CLI.ja.md) | [ビルド手順](BUILD.ja.md) | [ベンチマーク結果](BENCHMARKS.ja.md)
