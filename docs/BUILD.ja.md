<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: MIT -->
# ビルド手順（Build Guide）

[English](BUILD.md) | **日本語**

**ArcHitecture-core** は二層ライセンス（`LGPL-3.0-or-later AND MIT`、[`LICENSE`](../LICENSE) 参照）の完全自己完結構成であり、**完全オフライン**でビルドできます（ネットワーク通信・`FetchContent`・`third_party/`・外部同梱 DLL すべて 0）。基準ビルド時間：Windows 11 24H2 / AMD Zen 5（16C/32T）/ Intel oneAPI 2026 `icx` ＋ Ninja 環境で `architec.exe`（`generic-x86_64-v3`）約 89.9 秒。

---

## 1. 必要な環境（前提ツール）

- **OS**: Windows 11 24H2（x64）
- **コンパイラ**: Intel oneAPI Base Toolkit 2026（DPC++/C++ コンパイラ `icx`）＋ Windows 10/11 SDK（Win32 ランチャーアイコン組み込み用 `rc.exe`）
- **ビルドツール**: CMake 3.24 以上・Ninja（`winget install Kitware.CMake` / `winget install Ninja-build.Ninja`）
- **Python**: Python 3.11 以上（サーブ層・モデル導入・決定論アイコン生成・20 ゲート監査スクリプト用）

---

## 2. ワンステップビルド（推奨）

```bat
build.bat
build.bat --test
build.bat --preset zen5-b70-native
```

`build.bat` は `setvars.bat`（`%ONEAPI_ROOT%` → `C:\Program Files (x86)\Intel\oneAPI` → `C:\Program Files\Intel\oneAPI`）を自動検出し、`icx` / `cmake` / `ninja` の存在を確認して `build\` へビルドします。`--test` で CTest を連続実行し、`--no-test` で対話プロンプトを省略できます（`setup.bat` から内部使用）。

---

## 3. CPU ターゲットプリセット（`ArcHitecture-H` vs Zen 5 Native）

既定の `ArcHitecture-H`（`generic-x86_64-v3`）は、AVX-512 非搭載 CPU を含むすべての x86-64-v3 CPU（Intel Haswell 以降・AMD Zen 1 以降・Intel Core Ultra 等）で動作し、実行時の CPUID/XCR0 判定により **AMD Zen 5 AVX-512 / VNNI / VBMI**・AVX-VNNI・純 AVX2 を自動選択する単一バイナリを生成します。

| `ARCHI_CPU_TARGET` | ホストコンパイルフラグ | `build.bat` 呼び出し | ビルド先 |
|---|---|---|---|
| `generic-x86_64-v3`（既定） | `-march=x86-64-v3` のみ（`-march=native` 不使用、AVX-512 は専用 TU へ完全隔離） | `build.bat` または `build.bat --preset generic-x86_64-v3` | `build\` |
| `zen5-b70-native` | `-march=native`（全域 AVX-512 最適化） | `build.bat --preset zen5-b70-native` | `build-zen5\` |

`CMakePresets.json` からも同じプリセットを利用できます：

```bat
cmake --preset generic-x86_64-v3-release
cmake --build --preset generic-x86_64-v3-release
```

`generic-x86_64-v3` では AVX-512 命令は専用 5 TU（`expert.cpp`, `iq_avx512.cpp`, `tq_avx512.cpp`, `pinned_copy_avx512.cpp`, `vision_kernels_avx512.cpp`）のみに隔離され、他の汎用 `.obj` への混入がないことを機械監査できます：

```bat
python tools\audit_avx512_isa.py --build-dir build
```

動作確認用の実行時オーバーライド変数：`ARCHI_FORCE_AVX2=1`（純 AVX2 強制）、`ARCHI_NO_AVXVNNI=1`（AVX-VNNI 無効）、`ARCHI_FORCE_GENERIC_GPU=1`（B70 上で Arc Pro B65 動的プローブ経路を検証）。

---

## 4. 手動 CMake ビルド

Intel oneAPI 初期化済みシェル（`call "...\oneAPI\setvars.bat" intel64` 実行後）で実行します：

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx ^
  -DARCHI_CPU_TARGET=generic-x86_64-v3
cmake --build build --parallel
```

### 主なビルド成果物

| バイナリ | バージョン | サイズ目安 | 役割 |
|---|---|---:|---|
| `architec.exe` | `architec-core-1.5.0` | 約 28.52 MiB | 本線 `Qwen3.8-Flash-Next`（`UD-IQ4_XS` / `IQ3_S` / `Gyro-M`）、同梱 DLL 0 |
| `architec-q4.exe` | `architec-q4-1.5.0` | 約 29.14 MiB | 専用 `Qwen4-35B-A3B`（`ArcHitecture-F` / `F-loop`, `ARCHI_BUILD_Q4=ON`） |
| `architec-vision.exe` | `architec-vision-core-1.3.0` | 約 298.0 KiB | 純 CPU Vision ランナー（3 ISA 自動選択・GPU DLL 0・常駐 VRAM 0） |
| `architec-launcher.exe` | `architec-launcher-1.3.0` | 約 0.92 MiB | 純 C++20＋Win32 GUI ランチャー（マルチサイズアイコン内蔵・外部/GPU DLL 0） |
| `architec-device.exe`, `architec-gguf.exe`, `architec-dequant.exe`, `architec-plan.exe` | — | 約 74〜871 KiB | 独立 CLI 診断・検査・配置計画ユーティリティ |

### CMake オプション

| オプション | 既定値 | 説明 |
|---|---|---|
| `ARCHI_CPU_TARGET` | `generic-x86_64-v3` | CPU ターゲット（`generic-x86_64-v3` / `zen5-b70-native`） |
| `ARCHI_BUILD_Q4` | `ON` | `architec-q4.exe` および Q4 テスト群をビルド |
| `ARCHI_BUILD_TESTS` | `ON` | 全 43 CTest ターゲットをビルド |
| `ARCHI_BUILD_LAUNCHER` | `ON`（Windows） | Win32 `.rc` アイコン付き `architec-launcher.exe` をビルド |
| `ARCHI_WERROR` | `OFF` | コンパイラ警告をエラー扱い |

---

## 5. Win32 アプリアイコンリソース（ゼロ外部依存・決定論生成）

`architec-launcher.exe` は `own/launcher/architec_launcher.rc` と `own/launcher/architec_launcher.ico`（Windows SDK `rc.exe` でコンパイル）により、`16×16`・`32×32`・`48×48`・`256×256` の 4 サイズ 32-bit RGBA PNG-in-ICO アイコンをネイティブ埋め込みします。

`.ico` は Pillow や ImageMagick を使わず Python 3 標準ライブラリのみ（`math`, `struct`, `zlib`）で決定論生成・検証できます：

```bat
python tools\generate_launcher_icon.py --check
python tools\generate_launcher_icon.py
```

オリジナル SVG マスターは `assets/icon_master.svg` および `assets/favicon.svg` に配置しています（100% 自作 MIT）。

---

## 6. テスト ＆ 20 ゲート準拠監査

oneAPI 初期化済み（`setvars.bat` 適用済み）シェルから実行します：

```bat
ctest --test-dir build --output-on-failure
set ARCHI_FORCE_AVX2=1 && ctest --test-dir build --output-on-failure && set ARCHI_FORCE_AVX2=
python -m pytest
```

**43 件の CTest**（`archi_zero_deps_test`, `archi_q4_core_test`, `archi_q4_lang_guard_test`, `archi_q4_mtp_test`, `archi_q4_batch_test`, `archi_q4_top_nsigma_test`, `archi_q4_cvec_test`, `archi_q4_loop_test`, `archi_launcher_test`［663 件］等）と **353 件以上の Python テスト** を実行します。非 GPU の x86-64-v3 環境では GPU 専用テストのみ安全スキップされ、CPU・プロトコル・オラクル検証が全実行されます。

20 ゲートゼロ外部依存監査および ISA 監査：

```bat
python tools\audit_zero_deps.py ^
  --binary build\architec.exe ^
  --binary build\architec-q4.exe ^
  --binary build\architec-vision.exe ^
  --binary build\architec-launcher.exe
python tools\audit_avx512_isa.py --build-dir build
```

---

## 7. 再現可能リリース梱包

```bat
python tools\package_release.py --build-dir build --out-dir dist --version v1.5.0
python tools\package_release.py --out-dir dist --verify
```

決定論的アーカイブ（`ArcHitecture-core-<ver>-src.zip`, `ArcHitecture-core-<ver>-win-x64-b70-b65-x86_64_v3.zip`, `release-manifest.json`, `SHA256SUMS.txt`）を生成し、`dll_count=0`・`gguf_count=0`・`safetensors_count=0` を自動検証します。モデル重み（`*.gguf`, `*.safetensors`）・`data\`・`.venv\`・ローカル `config\architec.json` は絶対にアーカイブへ含めないでください。

---

## 8. Windows `icx` 浮動小数点契約（厳守事項）

- 検証済みビルドでは `architec.exe` の **`ContractionOff 13/275`** ＆ **`92/92`** 有効 SPIR-V（`13,315,068 B`、`v1.3.0`〜`v1.5.0` 1 バイト一致）、および `architec-q4.exe` の `96 images` / `ContractionOff 13/275`（増 0）を維持しています。
- `CMakeLists.txt` の既定フラグを維持し、fast-math・`-ffp-contract=fast`・`#pragma clang fp contract(off)` を追加しないでください。
- C / C++ 双方のコンパイラに `icx` を使用し、`CMAKE_BUILD_TYPE=Release` を維持してください。

関連ドキュメント：[GUI 説明書](GUI.ja.md) | [CLI 説明書・コマンドリスト](CLI.ja.md) | [ベンチマーク結果](BENCHMARKS.ja.md)
