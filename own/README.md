<!-- Origin: own (ArcHitecture) -->
# own/ - ArcHitecture-core Pure-MIT Implementation

All files under `own/` are licensed under the MIT License (`LICENSE`).
- `own/kernels/`: Intel Arc Pro B70 (Xe2) SYCL kernels and AMD Zen 5 AVX-512/AVX2 CPU kernels.
- `own/memory/`: HostArenaPager, ExpertCache, ExpertSource, PrefillStager, DenseLoader.
- `own/runtime/`: Session/Layer/Verify/Prefill drivers, Conversation cache/disk/state, CLI & serve loop.
- `own/spec/`: Speculative decoding controller, draft policy, suffix drafter, window set.
- `own/weights/`: GGUF reader/split, ModelSpec, scalar dequantizer, offline `.b70w` tooling.
- `own/serve/`: Standalone Python `:8080` OpenAI-compatible HTTP server.
- `own/harness/`: Live smoke/Vision and launch-guard verification scripts.
