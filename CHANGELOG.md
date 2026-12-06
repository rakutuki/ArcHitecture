<!-- Origin: own (ArcHitecture) -->
# Changelog

All notable changes to ArcHitecture-core are recorded here. The format follows Keep a Changelog; versions follow Semantic Versioning.

## [1.0.0] - 2026-12-06

First public release: a standalone, self-contained LLM inference engine for AMD Zen 5 + Intel Arc Pro B70 on Windows 11, re-structured from Strata (MIT) and XeStrata (LGPL-3.0-or-later) with most components replaced by independent implementations.

### Highlights
- **Dual-layer license.** `LGPL-3.0-or-later` with the GNU GPL version 3 Section 7 additional permission for the repository as a whole and `architec.exe`; `MIT` for the independently authored components (`architec-vision`, `own/serve/`, `tools/`, the `ACZ1` codec, the Zen 5 CPU traits, `.bat` launchers). Attribution to Strata, XeStrata and the ggml specification tables is in `NOTICE` and `THIRD_PARTY_NOTICES.md`.
- **Zero external dependencies.** 0 external library links, 0 `FetchContent`, 0 `third_party/`, 0 bundled external DLLs in `architec.exe` and `architec-vision.exe`.
- `architec.exe` (`architec-core-1.0.0`): 28.41 MiB (29,786,624 B). Offline clean build in 89.05 s. 92 SPIR-V device images, all 92/92 valid (`ContractionOff` 13/275).
- `architec-vision.exe` (`architec-vision-core-1.0.0`): 278.0 KiB (284,672 B), pure-CPU (0 GPU/SYCL imports, 0 resident VRAM). Clean build in 3.66 s, startup 48.74 ms.
- Self-contained test suite: 30/30 tests pass (including `archi_zero_deps_test` 5,492/5,492 and `archi_vision_test` 775/775 on Zen 5).
- Measured text inference (Qwen3.8-Flash-Next IQ3_S, Intel Arc Pro B70 32 GB, 64 GB DDR5-5600): cold prefill 12.85 s (32K) / 83.19 s (252K); decode about 82-103 tok/s (32K) and 77-80 tok/s (252K); warm startup about 4.2-4.3 s.

### Added
- Windows one-stop scripts: `setup.bat`, `build.bat`, `download_model.bat`, `start.bat`.
- `config/architec.example.json`, `requirements.txt`.
- License files: `LICENSE` (two-layer summary), `COPYING.LESSER`, `COPYING`, `NOTICE`, `own/LICENSE` (MIT), `THIRD_PARTY_NOTICES.md`.
- Documentation: `docs/BUILD.md`, `docs/USAGE_AND_BENCHMARKS.md`.
- OpenAI-compatible `:8080` server with SSE streaming, Tool Calling and Vision input.
- `ACZ1` conversation-folder codec, `architec-vision` pure-CPU vision runner.

### Notes
- Single-target by design: Zen 5 (AVX-512 / VNNI / VBMI), Intel Arc Pro B70 (Xe2), Windows 11 24H2.
