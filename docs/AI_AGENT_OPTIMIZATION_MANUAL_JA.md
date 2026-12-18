<!-- Origin: own (ArcHitecture) -->
# AI エージェント向け PC 最適化手順マニュアル (ArcHitecture v1.13.0)

対象エージェント: ローカル `Qwen4` (35B クラス) / `Qwen3.8` / `Gemini` / `Claude`
目的: ユーザーの PC ハードウェア規模をヘッドレス診断し、最適なプロファイル (`X / H / N / L / S`)・コンテキスト長・Speed Mode を決定論的に選定し、スモーク検証のうえ `config/profiles/ai-optimized.json` へ安全保存する。

## 0. 絶対禁止事項（安全ガード）

1. 以下のファイルは絶対に上書き・削除・改変しないこと。
   - 本番ロールバック保護設定: `config/prod-architec-*.json`
   - 工場出荷初期プロファイル 5 種: `X / H / N / L / S`
   - 稼働中の本番サーバー（例: ポート `:8080` で応答中の別プロセス）を無断停止しないこと。スモーク検証は空きポート（例: `:18089`）を使用する。
2. Control Vector の既定値は厳格に `enabled: false` を維持すること（ユーザー明示要求時のみ有効化）。
3. 既存の `.gguf` やモデルパックを無断削除しないこと。

## Step 1: ハードウェア診断 JSON の取得

リポジトリまたは展開先ルートで以下のコマンドを実行し、`logs/pc-diagnosis.json` を生成する。

```powershell
py -3 tools/diagnose_pc.py --json --out logs/pc-diagnosis.json --validate-schema
```

`ArcHitecture-X` のミラーパスを明示検証したい場合は `--primary-path` と `--mirror-path` を付与する。

```powershell
py -3 tools/diagnose_pc.py --json --primary-path "C:\models\pack_iq1s_p320" --mirror-path "X:\models\experts.bin" --out logs/pc-diagnosis.json --validate-schema
```

終了コードが `0` でない場合は即座に中断し、標準エラー出力をユーザーへ報告する。

### 読み取るべき必須フィールド

| JSON パス | 型 | 用途 |
|---|---|---|
| `memory.total_phys_gib` | float | 物理 RAM 容量 (GiB) |
| `memory.commit_limit_gib` | float | OS コミット上限 (物理 RAM + ページファイル, GiB) |
| `gpu.detected` | bool | GPU 検出成否 |
| `gpu.dedicated_vram_gib` | float | GPU 専用 VRAM 容量 (GiB) |
| `gpu.is_igpu_uma` | bool | iGPU 統合メモリ (UMA) 判定 |
| `storage.dual_nvme_distinct_physical_disks` | bool | 異なる物理ディスク番号の NVMe SSD が 2 台以上あるか |
| `storage.primary_drive.is_sata_or_slow` | bool | 本体ストレージが SATA / USB 等の低速バスか |
| `storage.same_physical_disk_for_mirror` | bool | ミラーが本体と同一物理 SSD 上の別パーティションか |
| `launcher_env.discovered_packs` | list | 導入済みモデルパック一覧 |

## Step 2: 数値閾値ベースの決定論的プロファイル選定表

以下の **Rule 1 から Rule 5 を上から順に評価し、最初に条件を満たした 1 つを採用** する。

| 評価順 | 条件 (すべて AND) | 採用プロファイル | 既定コンテキスト長 | `memory_profile` | 備考・必須制約 |
|---|---|---|---|---|---|
| Rule 1 | `gpu.is_igpu_uma == true` OR (`gpu.detected == true` AND `gpu.dedicated_vram_gib < 16.0`) OR `memory.total_phys_gib < 28.0` | `S` (`ArcHitecture-S`) | `65536` (`total_phys_gib < 28.0` なら `32768`) | `low-ram` | Qwen4-35B-A3B (`UD-IQ4_XS`)。環境変数 `ARCHI_UMA_L2_MIB=0` を推奨 |
| Rule 2 | `28.0 <= memory.total_phys_gib < 56.0` AND `gpu.dedicated_vram_gib >= 24.0` | `L` (`ArcHitecture-L`) | `131072` | `low-ram` | Qwen3.8 `Gyro-M TQ2_0`。`commit_limit_gib < 64.0` の場合はページファイル 32 GB 以上をユーザーへ案内 |
| Rule 3 | `memory.total_phys_gib >= 56.0` AND `gpu.dedicated_vram_gib >= 28.0` AND `storage.dual_nvme_distinct_physical_disks == true` AND `storage.same_physical_disk_for_mirror == false` AND `storage.primary_drive.is_sata_or_slow == false` AND `pack_iq1s` 系パック導入済み | `X` (`ArcHitecture-X`) | `262144` (`commit_limit_gib < 80.0` なら `131072`) | `standard` | DeepSeek-V4.1 748B (`architec-ds4.exe`)。ミラーは必ず別物理 NVMe に配置 |
| Rule 4 | `memory.total_phys_gib >= 56.0` AND `gpu.dedicated_vram_gib >= 28.0` AND 品質優先（既定） | `H` (`ArcHitecture-H`) | `262144` | `standard` | Qwen3.8 `UD-IQ4_XS` 高精度標準 |
| Rule 5 | `memory.total_phys_gib >= 56.0` AND `gpu.dedicated_vram_gib >= 28.0` AND 応答速度重視または `IQ3_S` のみ導入済み | `N` (`ArcHitecture-N`) | `262144` | `standard` | Qwen3.8 `GSQ-RCO-IQ3_S` バランス標準 |

### `ArcHitecture-X` Speed Mode 決定表 (Rule 3 該当時のみ)

| 用途 | Speed Mode | CLI フラグ |
|---|---|---|
| 既定・完全無劣化優先 | `lossless` | `--expert-used 6 --expert-cum-mass 1.0 --l1-dynamic-promote 0` |
| 品質維持＋高速化両立 | `smart_hybrid` | `--expert-used 6 --expert-cum-mass 0.85 --expert-adapt-start-layer 16 --expert-min-used 4 --l1-dynamic-promote 1 --l1-promote-hits 3` |
| 20+ tok/s 狙い | `turbo_20plus` | `--expert-used 5 --l1-dynamic-promote 1 --l1-promote-hits 3` |
| 最高速度優先 | `max_speed` | `--expert-used 4 --l1-dynamic-promote 1 --l1-promote-hits 3` |

### 既定温度・思考トークン上限・ガード設定

| 項目 | 既定推奨値 | 変更条件 |
|---|---|---|
| `default_temperature` | 未設定 (`null`: モデル自動) | 決定論的出力が必要な場合のみ `0.0`、一般チャットは `0.6` |
| `reasoning_budget_tokens` | `0` (無制限) | 応答遅延を抑えたい場合は `2048` または `4096`、思考出力不要時は `default_enable_thinking: false` |
| `lang_guard` | `enabled: false, mode: "off"` | 日本語専用運用時のみ `enabled: true, mode: "auto"` |
| `control_vector` | `enabled: false` | 常に既定 OFF。ユーザーが明示指定したときのみ有効化 |

## Step 3: 短時間スモーク検証と機械可読な合格閾値

候補設定を一時ファイル `logs/ai-candidate.json`（空きポート `18089` 指定）として書き出し、短時間起動して以下 4 点を検証する。

```powershell
# 1. 空きポート確認（稼働中サービスが無いことを確認）
py -3 -c "import socket, sys; s=socket.socket(); rc=s.connect_ex(('127.0.0.1', 18089)); s.close(); sys.exit(1 if rc==0 else 0)"

# 2. サーバーを短時間起動して /health と /v1/chat/completions を検証
# (本番ポート :8080 には絶対に接続・停止しないこと)
```

### 合格閾値（全項目 PASS が必須）

| 指標 | 合格条件 | 取得元 |
|---|---|---|
| HTTP ヘルスチェック | `GET /health` が HTTP `200` かつ `loaded == true` | `/health` |
| 空き VRAM 下限 | `vram_free_mib >= 1100` | `/metrics` (`vram_free_mib`) |
| ワーキングセット膨張 | `ws_bloat_gib <= 0.05` (推論前後の差分) | プロセス計測 / `/metrics` |
| 推論エラー件数 | `error_count == 0` かつ短文リクエストが HTTP `200` で完走 | `/v1/chat/completions` |
| 日本語ガード整合 (有効時のみ) | `non_jis == 0` | 出力文字検査 |

### スモーク失敗時の自動フォールバック順序

1. `vram_free_mib < 1100` または OOM 発生時:
   - `max_context` を半減する（`262144 -> 131072 -> 65536 -> 32768`）。
   - それでも不合格ならプロファイルを 1 段下げる: `X -> H -> N -> L -> S`。
2. `S` プロファイルかつ `max_context == 32768` でも不合格の場合は、構成保存を中止しエラー詳細をユーザーへ報告する。

## Step 4: 安全保存と失敗時ロールバック手順

Step 3 の全合格閾値を満たした場合のみ、ポート番号をユーザー希望値（既定 `8080`）へ戻したうえで `config/profiles/ai-optimized.json` へ原子的に保存する。

1. 既存の `config/profiles/ai-optimized.json` が存在する場合は、先に `config/profiles/ai-optimized.json.bak` へ退避コピーする。
2. `config/profiles/ai-optimized.json.tmp` へ UTF-8（改行 LF）で書き出し、JSON 構文を再パース検証してから `os.replace()` で置換する。
3. 保存完了後、一時ファイル `logs/ai-candidate.json` を削除する。
4. Dynamic L1 を有効化した `ArcHitecture-X` の運用中に会話コンテキストを切り替える場合は、`POST /v1/conv/reset` を呼び出して初期 STRP L1 コアへ軽量復帰させる。

### 失敗時ロールバック手順

保存後または次回起動で異常が検出された場合は、以下を即座に実行する。

1. `config/profiles/ai-optimized.json.bak` が存在すれば `config/profiles/ai-optimized.json` へ戻す。
2. `.bak` が存在しない場合は `config/profiles/ai-optimized.json` を削除し、GUI ランチャーの工場出荷初期プロファイル（`H` または `L` または `S`）へ復帰させる。
3. `config/prod-architec-*.json` は一切変更していないため、本番環境は常に無傷のまま維持される。
