# Phase 5.10 Extension — Recommended Hardware & Agent Profiles (Future Guidance)

*Note: Existing production defaults in [backend/core/config.py](../../backend/core/config.py) and [backend/core/profiles.py](../../backend/core/profiles.py) were **intentionally preserved** during Phase 5.10 evaluation.*

## Evidence-Driven Profile Recommendations for 4 GB RTX 3050 + 16 GB RAM

| Profile | STT (`Faster Whisper`) | LLM (`Ollama`, `think=False`, `ctx=2048`) | TTS (`Kokoro`) | Measured Performance & Role |
| :--- | :--- | :--- | :--- | :--- |
| **`fast` (Keep Default)** | `base.en`, **`cuda` / `int8_float16`**, `beam=1` | **`qwen3:1.7b`** (`100%` GPU offload, `1827–1845 MiB` total peak VRAM) | **Kokoro ONNX** `CPUExecutionProvider` (`intra=4, inter=1`, `SentenceBuffer` clause splitting) | Best overall production profile: `121.91 tok/s`, TTFT `0.059 s`, Voice Cond A 1stAudio med `4.80 s` (`P95 4.98 s`), Cond I `2.04 s`, Conversation `95.0%`, Tool Dev `96.0%`, `0/54` WS errors. |
| **`balanced` (Keep Default)** | `base.en`, `auto` (`cuda` preferred), `beam=1` | **`qwen3:1.7b`** (`100%` GPU offload) | **Kokoro PyTorch** (fallback runtime) | Retains existing fallback TTS runtime parity without changing LLM residency. |
| **`high_accuracy` (Multilingual / Complex Docs)** | **`small`**, `auto` (`cuda`/`cpu`), `beam=3` (required for `hi`/`es`/`fr`) | **`qwen3:1.7b`** (preserve over `qwen3:4b`) | **Kokoro ONNX** `intra=4, inter=1` | Required whenever `language != "en"`. Benchmark proved `qwen3:4b` degrades RAG (`68%` vs `84%`), Tools (`41.5%` blended / `40.00%` weighted vs `95.5%` / `95.71%`), and Conversation (`67.5%` vs `95.0%`), so **`high_accuracy` must NOT switch to `qwen3:4b`**. |
| **`cpu_fallback` (No CUDA / Low VRAM)** | `base.en`, `cpu` / `int8`, **`cpu_threads=4`**, `beam=1` | `qwen3:1.7b` (or CPU Ollama) | **Kokoro ONNX** **`intra=4, inter=1`** | Tested under `D_t4`: `0.514 s` standalone STT, `1.628 s` short TTS; `intra=4` avoids P/E-core thrashing against `cpu_threads=4`. |

## Specific Parameter Guidance
1. **Kokoro ONNX Threads (`4` vs `8`):** `intra_op=8` improved standalone short TTS by `~7.6%` (`1.5035 s` vs `1.6275 s`), whereas **`intra_op=4, inter_op=1` (current default)** prevents CPU oversubscription alongside Whisper CPU fallback and FastAPI/BGE ingestion (`6.6×` first-chunk speedup already comes from `SentenceBuffer` clause splitting: `0.3985 s` vs `2.6416 s`).
2. **STT Device (`cuda` vs `cpu`):** Under `qwen3:1.7b`, keeping Whisper `base.en` on `cuda` (`int8_float16`) uses only **`161 MiB`** extra VRAM and cuts STT latency `~5.7×` (`0.090 s` vs `0.514 s` on standalone fixtures) with zero VRAM contention.
3. **Dynamic `1.7B <-> 4B` Routing:** Rejected for real-time voice due to **`5.48–10.10 s` per-switch Ollama reload penalty** plus `4B` disqualification.
4. **Do NOT use `qwen3:4b` (`Thinking-2507`) in any voice profile.** Only evaluate an explicit *non-Thinking Instruct* `3B–4B` checkpoint (`Qwen2.5-3B-Instruct`, or future `Qwen3-4B-Instruct` non-thinking GGUF) in a future dedicated approval cycle if upgrading reasoning further.
