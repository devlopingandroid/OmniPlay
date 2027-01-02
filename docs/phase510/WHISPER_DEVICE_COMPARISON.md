# Phase 5.10 Extension — Faster Whisper Device, Thread & Order-ID Benchmark

**Source Artifact:** [whisper_order_id_eval.json](../../experiments/phase510/ext/results/vram_and_tuning/whisper_order_id_eval.json)  
**Evaluation Corpus:** `11` synthetic Kokoro-rendered spoken audio fixtures (`8` clean + `3` additive Gaussian noise variants `σ=0.015`) testing Order/Ticket/Part IDs (`NR-1001`, `NR-1002`, `NR-1010`, `NR-1101`, `NR-9999`, digit-by-digit `N R dash 1 0 0 1`, `MR-1001`, alphanumeric `ORD-402B` / `A7-882`).  
*Note:* Because fixtures are TTS-synthesized speech (`audio_order_ids/`), results isolate Whisper `base.en` acoustic decoding behavior rather than real-microphone accent variation.

## 1. CUDA vs CPU (`int8`) Inference Latency & Accuracy

| Configuration | Device / Compute | Beam | Hints (`initial_prompt`) | Raw Exact | Normalized Exact (`[a-z0-9]`) | Median Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cuda_beam1_no_hints` | `cuda` / `int8_float16` | `1` | Off | `1/11` (`9.09%`) | **`7/11` (`63.64%`)** | `0.0900 s` (`P95 0.1044 s`) |
| `cuda_beam3_no_hints` | `cuda` / `int8_float16` | `3` | Off | `1/11` (`9.09%`) | **`7/11` (`63.64%`)** | `0.1043 s` |
| `cuda_beam5_no_hints` | `cuda` / `int8_float16` | `5` | Off | `1/11` (`9.09%`) | **`7/11` (`63.64%`)** | `0.1241 s` |
| `cuda_beam1_with_hints` | `cuda` / `int8_float16` | `1` | **On** | `4/11` (`36.36%`) | `6/11` (`54.55%`) | **`0.0875 s`** |
| `cuda_beam3_with_hints` | `cuda` / `int8_float16` | `3` | **On** | **`5/11` (`45.45%`)** | `6/11` (`54.55%`) | `0.0954 s` |
| `cpu_t4_beam1_no_hints` | `cpu` / `int8` (`t=4`) | `1` | Off | `1/11` (`9.09%`) | `7/11` (`63.64%`) | `0.5142 s` |
| `cpu_t4_beam3_with_hints` | `cpu` / `int8` (`t=4`) | `3` | **On** | **`5/11` (`45.45%`)** | `5/11` (`45.45%`) | `0.5389 s` |

## 2. Voice Pipeline Integration Impact (`configs_a_to_g_sweep.json` & `voice_ext.json`)
- **Whisper CUDA `int8_float16` Footprint:** Only **`161 MiB` VRAM** (`03_whisper_alone`), leaving `>2.1 GiB` VRAM headroom alongside `qwen3:1.7b` (`100%` GPU offload, total voice peak `1827 MiB`).
- **Voice WebSocket Real STT Latency (`1.7B` AC `voice_ext.json`):** Median STT latency across Conditions A–I ranged **`0.3388 s`–`0.5920 s`** (`0.4013 s` in Condition A), **5.7× faster** than CPU `int8` on standalone Order-ID clips (`0.090 s` vs `0.514 s`), with zero GPU memory contention under `qwen3:1.7b`.
- **CPU Thread Sweep (`2 / 4 / 6 / 8` under `D_*`):** Moving Whisper to CPU freed ~`104 MiB` GPU VRAM (`2411` vs `2515 MiB` under 4B), which **did not increase `4B` GPU offload** (remained `72.2%`) and added `~0.42 s` latency per STT call plus CPU contention with Kokoro ONNX.

## 3. Observed Order-ID Failure Patterns & Recommendation
- Repeated double-digit confusion in `base.en`:
  - `"NR-1001"` -> **`"NR-101"`** (dropped repeated zero, failed even with `hints` and `beam=3`)
  - `"NR-1002"` -> **`"NR-10002"`** (inserted extra zero without hints; fixed by `cpu_t4_beam3_with_hints`, missed on CUDA beam 3)
  - `"NR-1101"` -> `"NR-1,101"` (fixed by normalization without hints) -> **`"NR-11001"`** when hints biased repeated zeros!
  - `"MR-1001"` -> `"Mr. 1001"` (abbreviation expansion) or `"MR-101"` with hints.
- **Takeaways:**
  1. Keep **`cuda` / `int8_float16`** (`beam=1` default for Fast profile; `161 MiB` VRAM) with `cpu` / `int8` (`t=4`) strictly as automatic fallback.
  2. Vocabulary hints boost exact punctuation/hyphen formatting (`raw_exact` `9.09% -> 45.45%`), **but** excessive similar IDs in hints can slightly over-bias zero counts (`normalized_exact` `63.64% -> 54.55%`). Keep hints concise (brand/product names) and retain clarification prompts / regex normalization (`NR 1001` -> `NR-1001`) rather than silent guesses.
