<!-- Origin: own (ArcHitecture) -->
# AI Agent PC Optimization Runbook (ArcHitecture v1.14.0)

Target agents: Local `Qwen4` (35B class) / `Qwen3.8` / `Gemini` / `Claude`
Goal: Run headless PC hardware diagnostics, deterministically select the optimal profile (`X / H / N / L / S`), context length, and Speed Mode, verify with a short smoke test, and safely save to `config/profiles/ai-optimized.json`.

## 0. Hard Safety Guards (Never Violate)

1. Never overwrite, delete, or modify:
   - Production rollback-protected configs: `config/prod-architec-*.json`
   - Read-only factory profiles: `X / H / N / L / S`
   - Any running production server (for example on port `:8080`). Always run smoke tests on a free port such as `:18089`.
2. Keep Control Vector strictly `enabled: false` by default unless the user explicitly asks to enable it.
3. Never delete existing `.gguf` weights or model pack directories.

## Step 1: Collect Hardware Diagnosis JSON

Run the headless diagnostics script from the repository or package root to produce `logs/pc-diagnosis.json`:

```powershell
py -3 tools/diagnose_pc.py --json --out logs/pc-diagnosis.json --validate-schema
```

When verifying an `ArcHitecture-X` dual-NVMe mirror setup, pass `--primary-path` and `--mirror-path` explicitly:

```powershell
py -3 tools/diagnose_pc.py --json --primary-path "C:\models\pack_iq1s_p320" --mirror-path "X:\models\experts.bin" --out logs/pc-diagnosis.json --validate-schema
```

If the exit code is non-zero, abort immediately and report stderr to the user.

### Required Fields to Read

| JSON Path | Type | Meaning |
|---|---|---|
| `memory.total_phys_gib` | float | Physical RAM capacity (GiB) |
| `memory.commit_limit_gib` | float | OS commit limit (physical RAM + pagefile, GiB) |
| `gpu.detected` | bool | Whether a GPU adapter was detected |
| `gpu.dedicated_vram_gib` | float | Dedicated GPU VRAM (GiB) |
| `gpu.is_igpu_uma` | bool | Integrated GPU UMA flag |
| `storage.dual_nvme_distinct_physical_disks` | bool | True if at least 2 distinct physical NVMe SSDs exist |
| `storage.primary_drive.is_sata_or_slow` | bool | True if the primary pack drive is on SATA / USB / slow bus |
| `storage.same_physical_disk_for_mirror` | bool | True if mirror resides on another partition of the same physical SSD |
| `launcher_env.discovered_packs` | list | Discovered local model packs |

## Step 2: Deterministic Threshold Decision Table

Evaluate **Rule 1 through Rule 5 in strict top-down order** and select the first matching rule.

| Priority | Condition (all AND) | Profile | Default Context | `memory_profile` | Notes & Constraints |
|---|---|---|---|---|---|
| Rule 1 | `gpu.is_igpu_uma == true` OR (`gpu.detected == true` AND `gpu.dedicated_vram_gib < 16.0`) OR `memory.total_phys_gib < 28.0` | `S` (`ArcHitecture-S`) | `65536` (`32768` if `total_phys_gib < 28.0`) | `low-ram` | Qwen4-35B-A3B (`UD-IQ4_XS`). Recommend `ARCHI_UMA_L2_MIB=0` |
| Rule 2 | `28.0 <= memory.total_phys_gib < 56.0` AND `gpu.dedicated_vram_gib >= 24.0` | `L` (`ArcHitecture-L`) | `131072` | `low-ram` | Qwen3.8 `Gyro-M TQ2_0`. Advise >= 32 GB pagefile when `commit_limit_gib < 64.0` |
| Rule 3 | `memory.total_phys_gib >= 56.0` AND `gpu.dedicated_vram_gib >= 28.0` AND `storage.dual_nvme_distinct_physical_disks == true` AND `storage.same_physical_disk_for_mirror == false` AND `storage.primary_drive.is_sata_or_slow == false` AND `pack_iq1s` pack discovered | `X` (`ArcHitecture-X`) | `262144` (`131072` if `commit_limit_gib < 80.0`) | `standard` | DeepSeek-V4.1 748B (`architec-ds4.exe`). Mirror must be on a separate physical NVMe |
| Rule 4 | `memory.total_phys_gib >= 56.0` AND `gpu.dedicated_vram_gib >= 28.0` AND quality-first (default) | `H` (`ArcHitecture-H`) | `262144` | `standard` | Qwen3.8 `UD-IQ4_XS` high-accuracy default |
| Rule 5 | `memory.total_phys_gib >= 56.0` AND `gpu.dedicated_vram_gib >= 28.0` AND speed-balanced or only `IQ3_S` installed | `N` (`ArcHitecture-N`) | `262144` | `standard` | Qwen3.8 `GSQ-RCO-IQ3_S` balanced default |

### `ArcHitecture-X` Speed Mode Table (Rule 3 Only)

| Goal | Speed Mode | Engine CLI Flags |
|---|---|---|
| Default / lossless accuracy | `lossless` | `--expert-used 6 --expert-cum-mass 1.0 --l1-dynamic-promote 0` |
| Quality + speed hybrid | `smart_hybrid` | `--expert-used 6 --expert-cum-mass 0.85 --expert-adapt-start-layer 16 --expert-min-used 4 --l1-dynamic-promote 1 --l1-promote-hits 3` |
| 20+ tok/s throughput target | `turbo_20plus` | `--expert-used 5 --l1-dynamic-promote 1 --l1-promote-hits 3` |
| Maximum speed | `max_speed` | `--expert-used 4 --l1-dynamic-promote 1 --l1-promote-hits 3` |

### Default Temperature, Reasoning Budget, and Guards

| Setting | Recommended Default | Override Condition |
|---|---|---|
| `default_temperature` | unset (`null`: model auto) | Set `0.0` for deterministic tasks or `0.6` for general chat |
| `reasoning_budget_tokens` | `0` (unlimited) | Set `2048` or `4096` to bound latency, or `default_enable_thinking: false` to disable thinking |
| `lang_guard` | `enabled: false, mode: "off"` | Enable `mode: "auto"` only for Japanese-focused deployments |
| `control_vector` | `enabled: false` | Always OFF by default; enable only on explicit user request |

## Step 3: Short Smoke Verification & Pass Thresholds

Write the candidate config to a temporary file `logs/ai-candidate.json` bound to a free port (such as `18089`), launch briefly, and verify all metrics below:

```powershell
# 1. Confirm port 18089 is unused before launching
py -3 -c "import socket, sys; s=socket.socket(); rc=s.connect_ex(('127.0.0.1', 18089)); s.close(); sys.exit(1 if rc==0 else 0)"
```

### Mandatory Pass Thresholds (All Must Pass)

| Metric | Pass Criterion | Source |
|---|---|---|
| Health check | `GET /health` returns HTTP `200` and `loaded == true` | `/health` |
| Free VRAM floor | `vram_free_mib >= 1100` | `/metrics` (`vram_free_mib`) |
| Working set bloat | `ws_bloat_gib <= 0.05` (delta before vs after short inference) | Process metrics / `/metrics` |
| Inference errors | `error_count == 0` and short completion returns HTTP `200` | `/v1/chat/completions` |
| Language Guard (if enabled) | `non_jis == 0` | Output character check |

### Deterministic Fallback Ladder on Smoke Failure

1. If `vram_free_mib < 1100` or OOM occurs:
   - Halve `max_context` (`262144 -> 131072 -> 65536 -> 32768`).
   - If still failing, step down one profile along `X -> H -> N -> L -> S`.
2. If `S` at `max_context == 32768` still fails, do not save the config and report the exact failure to the user.

## Step 4: Safe Atomic Save & Rollback Procedure

Only after all Step 3 thresholds pass, restore the user's target port (default `8080`) and save atomically to `config/profiles/ai-optimized.json`:

1. If `config/profiles/ai-optimized.json` already exists, copy it to `config/profiles/ai-optimized.json.bak` first.
2. Write UTF-8 (LF newlines) to `config/profiles/ai-optimized.json.tmp`, verify valid JSON by re-parsing it, and commit via `os.replace()`.
3. Delete the temporary `logs/ai-candidate.json`.
4. When operating `ArcHitecture-X` with Dynamic L1 enabled, call `POST /v1/conv/reset` between unrelated conversations to restore the initial STRP L1 core cleanly.

### Rollback Procedure on Failure

If a regression is detected after saving or on the next launch:

1. Restore `config/profiles/ai-optimized.json.bak` over `config/profiles/ai-optimized.json` if present.
2. Otherwise remove `config/profiles/ai-optimized.json` and switch back to the matching read-only factory profile (`H`, `L`, or `S`) in the GUI launcher.
3. Because `config/prod-architec-*.json` is never modified, production rollback baselines remain intact.
