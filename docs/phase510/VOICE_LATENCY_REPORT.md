# Phase 5.10 Extension — End-to-End Voice Latency & Kokoro ONNX Tuning Report

**Source Artifacts:** [qwen3_1_7b_ac/voice_ext.json](../../experiments/phase510/ext/results/qwen3_1_7b_ac/voice_ext.json), [qwen3_4b_ac/voice_ext.json](../../experiments/phase510/ext/results/qwen3_4b_ac/voice_ext.json), [kokoro_tuning_eval.json](../../experiments/phase510/ext/results/vram_and_tuning/kokoro_tuning_eval.json), [dynamic_switching_overhead.json](../../experiments/phase510/ext/results/vram_and_tuning/dynamic_switching_overhead.json)

## 1. Real WebSocket Voice Performance (`qwen3:1.7b` AC Baseline — 54/54 Successful Turns)

*All Conditions A–G & I had `0` failures and `0` negative timing metrics (`vad_delay_ms = 500.0 ms`, `Whisper base.en cuda/int8_float16`, `Kokoro ONNX intra=4`).*

| Condition | Turns OK | STT Med (s) | LLM TTFT Med (s) | TTS 1st Chunk Med (s) | 1st Audio Sent Med / P90 / P95 / P99 (s) | Server Total Med (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A: Normal (`10` warm reps)** | `10/10` | `0.4013` | `0.0722` | `4.1883` | **`4.7982` / `4.9535` / `4.9812` / `4.9812`** | `12.2192` |
| **B: RAG (`10` reps, `100%` grounded)** | `10/10` | `0.4937` | `0.0874` | `5.7515` | `6.5302` / `6.6393` / `6.8776` / `6.8776` | `13.3405` |
| **C: Read Tool (`10` reps)** | `10/10` | `0.3388` | `0.3598` | `2.9228` | `4.0124` / `5.3484` / `5.3658` / `5.3658` | `6.9234` |
| **D: RAG + Tool (`10` reps)** | `10/10` | `0.4099` | `0.5673` | `5.9517` | `8.2039` / `9.3377` / `9.4334` / `9.4334` | `12.6515` |
| **E: Multi-turn Memory (`3`)** | `3/3` | `0.4336` | `0.4264` | `3.4374` | `4.1544` / `6.9040` / `6.9040` / `6.9040` | `9.1538` |
| **F: Confirm Workflow (`1`)** | `1/1` | `0.5920` | `0.5496` | `3.7138` | `4.9399` | `8.4106` |
| **G: Long Context 16-msg (`5`)** | `5/5` | `0.4671` | `0.1479` | `3.4496` | `4.2002` / `4.2371` / `4.2371` / `4.2371` | `14.6178` |
| **I: Consecutive Burst (`5`)** | `5/5` | `0.4230` | `0.0814` | **`1.4460`** | **`2.0441` / `2.0811` / `2.0811` / `2.0811`** | `14.6089` |

### Why Condition I (`2.04 s`) Was 2.35× Faster Than Condition A (`4.80 s`)
Look at **`tts_first_chunk_s`**: `4.1883 s` in Condition A vs `1.4460 s` in Condition I — because when Condition A's assistant text starts with a full clause/sentence vs a short opening sentence/clause (`SentenceBuffer`), **Kokoro ONNX synthesis time dominates `83%–88%` of response-start latency!** Meanwhile STT takes only `~0.40 s` and Qwen3 1.7B TTFT takes only `~0.07 s`!

---

## 2. WebSocket Voice Comparison (`qwen3:4b` — Severe Failures: `18/54` OK / `36/54` Failed)
- **`A_normal` (`0/10`), `C_tools` (`0/10`), `D_rag_and_tools` (`0/10`), `E_multi_turn` (`0/3`):** **All failed** (`WS_INACTIVITY_TIMEOUT_SECONDS=30.0` or `45.0 s` turn timeout) due to `qwen3:4b` speaking long leaked chain-of-thought monologues (measured up to `40.79 s` TTS audio on `B_rag`) and `~7 s` tool decision latency.
- **`B_rag` (`7/10`):** Median 1st audio `4.0325 s`, server total `18.6776 s`, `3/10` `inactivity_timeout`.
- **`F_confirmation` (`1/1`):** 1st audio `8.4542 s`, total `24.5237 s`, **failed to invoke confirmation tool**.
- **`G_long_context` (`5/5`) / `I_consecutive` (`5/5`):** `4.3395 s` (`total 14.4559 s`) and `3.8169 s` (`total 14.6428 s`).

---

## 3. Kokoro ONNX Threading & `SentenceBuffer` Segmentation (`kokoro_tuning_eval.json`)

| Thread Setting | Init / Warm (s) | Short Reply Med (RTF) | Medium Reply Med (RTF) | Long Reply 1st / Total (s) |
| :--- | :--- | :--- | :--- | :--- |
| `intra=2, inter=1` | `0.880 / 0.630` | `2.6579 s` (`0.542`) | `4.2766 s` (`0.521`) | `4.1706 / 9.2687` |
| **`intra=4, inter=1` (Default)** | `0.896 / 0.389` | `1.6275 s` (`0.332`) | `2.6426 s` (`0.322`) | `2.6280 / 5.8318` |
| `intra=6, inter=1` | `0.900 / 0.429` | `1.7867 s` (`0.364`) | `2.8653 s` (`0.349`) | `2.8455 / 6.3150` |
| **`intra=8, inter=1`** | `1.021 / 0.406` | **`1.5035 s` (`0.306`)** | **`2.4812 s` (`0.302`)** | **`2.5346 / 5.5615`** |
| `intra=4, inter=2` | `1.018 / 0.392` | `1.6011 s` (`0.326`) | `2.8195 s` (`0.343`) | `2.7991 / 6.0360` |

*Note:* `intra=6` regressed slightly (`i5-12500H` has 4 P-cores + 8 E-cores; `intra=6` hits heterogeneous core scheduling), while **`intra=8, inter=1`** achieved fastest median TTS (`-7.6%` vs `intra=4`), though **`intra=4` remains safest under CPU contention** when Whisper falls back to CPU.

**Segmentation Impact on Long Reply:**
- `prod_first60_max110` (existing production): **`4` segments, 1st chunk `0.3985 s`** (`total 6.6567 s`)
- `compact_first36_max90`: `5` segments, 1st chunk `0.4354 s` (`total 6.5946 s`)
- `sentence_only_max140`: `3` segments, 1st chunk **`2.6416 s`** (`total 5.9783 s`)
-> Production `SentenceBuffer` clause splitting cuts standalone first-chunk latency **`6.6×`** (`2.64 s -> 0.40 s`) and should be preserved!

---

## 4. Dynamic Ollama Model Switching Overhead (`dynamic_switching_overhead.json`)
- Warm `qwen3:1.7b` baseline init: `4.8892 s`
- Unload `1.7B` -> Load `4B`: **`10.1046 s`** (`8.9660 s` Ollama load)
- Unload `4B` -> Load `1.7B`: **`5.4816 s`** (`4.3367 s` Ollama load)
- **Conclusion:** Per-turn dynamic model switching adds `5.5–10.1 s` blocking penalty and is unsuitable for interactive voice turns.
