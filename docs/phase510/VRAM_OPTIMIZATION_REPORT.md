# Phase 5.10 Extension — VRAM & Memory Optimization Report

**Hardware:** Intel Core i5-12500H, `15.68 GiB` System RAM (`~3.65–4.10 GiB` free at idle), NVIDIA RTX 3050 Laptop GPU (`4096 MiB` total / `3962 MiB` free idle, Driver `610.91`), Windows 11, Ollama `0.40.26`.  
**Source Artifacts:** [qwen3_4b_progressive_fit.json](../../experiments/phase510/ext/results/vram_and_tuning/qwen3_4b_progressive_fit.json), [configs_a_to_g_sweep.json](../../experiments/phase510/ext/results/vram_and_tuning/configs_a_to_g_sweep.json)

## 1. Can `qwen3:4b` and Faster Whisper Fit in 4 GB VRAM Without OOM?

**Yes without hard CUDA OOM (`oom_error = False`), NOT at 100% GPU residency.**

Across the 12-step progressive fit test (`qwen3:4b`, `num_ctx=2048`, Whisper `base.en` `cuda/int8_float16`, Kokoro ONNX CPU, BGE embeddings CPU):
- **Idle (`01_idle`):** `0 MiB` used (`3962 MiB` free), `36°C`.
- **Qwen3 4B alone (`02_llm_alone`):** Ollama reports `3078.4 MB` total footprint, **`2222.2 MB` VRAM (`72.2%` GPU offload)**; `27.8%` (`~856 MB`) spills to system RAM/CPU. Peak GPU counter: `2299 MiB`.
- **Whisper CUDA alone (`03_whisper_alone`):** **`161 MiB` VRAM** (`3802 MiB` free).
- **Both loaded (`04_both_loaded`):** Peak `2507 MiB` VRAM; `qwen3:4b` stays at `72.2%` GPU offload (`wall=7.4033 s`).
- **Full STT + LLM + Kokoro + RAG + Tool + Long Multi-Turn (`07..12`):** Peak VRAM stays **`2507–2539 MiB`** (`1424–1456 MiB` free), zero CUDA OOMs (`oom_error=False`), minimum free system RAM reaches `1.67 GB` at step 12, peak GPU temp reaches `66.0°C` (`77.68 W`).

Because `2222 MiB` (LLM partial offload) + `~161 MiB` (Whisper CUDA) + runtime/WDDM overhead stays around `~2.5 GiB` out of `3.96 GiB` free VRAM, Whisper CUDA and Qwen3 4B fit concurrently—**however**, Ollama refuses 100% GPU layer placement (`72.2%` cap at `ctx=2048`) to keep room in WDDM/Windows `4 GB` budget, leaving nearly one-third of Qwen3 4B transformer layers executing on CPU across PCIe/RAM.

---

## 2. Configuration Optimization Sweep (Configs A–G)

Each configuration ran cold load + 3 warm STT/LLM voice pipeline iterations (`configs_a_to_g_sweep.json`):

| Config ID | Setup (`qwen3:4b` except G) | Status | Cold Load (s) | LLM Wall Med (s) | TPS Med | Peak VRAM (MiB) | GPU Offload % | Min Free RAM (GB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A** | `4B` GPU + Whisper **CUDA** (`ctx=2048`) | OK | `5.5979` | `1.8905` | `35.35` | `2515` | `72.2%` | `2.65` |
| **B** | `4B` GPU + Whisper **CUDA** (`ctx=1024`) | OK | `4.3946` | `1.7661` | **`38.46`** | `2547` | `76.2%` | `2.85` |
| **C1** | `4B` `num_batch=128` + Whisper **CUDA** (`ctx=2048`) | OK | `4.3036` | **`1.7513`** | `37.30` | `2549` | `74.5%` | `2.75` |
| **C2** | `4B` `FlashAttn=1` + `KV=q8_0` (`ctx=2048`, port `11435`) | OK | `6.4662` | `2.0391` | `30.42` | `2579` | **`78.3%`** | `2.68` |
| **D (t=2)** | `4B` GPU + Whisper **CPU int8 `t=2`** (`ctx=2048`) | OK | `4.4613` | `1.8507` | `35.15` | `2411` | `72.2%` | `2.54` |
| **D (t=4)** | `4B` GPU + Whisper **CPU int8 `t=4`** (`ctx=2048`) | OK | `4.9244` | `1.8710` | `35.04` | `2411` | `72.2%` | `2.52` |
| **D (t=6)** | `4B` GPU + Whisper **CPU int8 `t=6`** (`ctx=2048`) | OK | `4.5224` | `1.8633` | `35.55` | `2411` | `72.2%` | `2.51` |
| **D (t=8)** | `4B` GPU + Whisper **CPU int8 `t=8`** (`ctx=2048`) | OK | `4.7545` | `1.9428` | `35.36` | `2411` | `72.2%` | `2.51` |
| **E** | `4B` `num_gpu=24` + Whisper **CUDA** (`ctx=2048`) | OK | `3.8700` | `2.3511` | `24.87` | **`2223`** | `61.6%` | `2.70` |
| **F** | `4B` `ctx=4096` + Whisper **CPU int8 `t=4`** | OK | `4.5739` | `2.0468` | `29.66` | `2433` | `66.2%` | `2.64` |
| **G** | **`1.7B`** GPU + Whisper **CUDA** (`ctx=2048`) | **OK** | `4.0408` | **`0.9089`** | **`120.81`** | **`1747`** | **`100.0%`** | **`3.10`** |

## 3. Key Architectural Insights
1. **Why Config G (`1.7B`) dominates:** At `1747 MiB` total VRAM (`100.0%` GPU offload) + Whisper CUDA (`~161 MiB`), zero layers spill over PCIe/RAM, yielding **`120.81 tok/s`** (`3.4×–4.9×` faster than every `4B` tuning variant) and `3.10 GB` minimum free system RAM.
2. **Flash Attention + `q8_0` KV (`C2`):** Increased GPU offload from `72.2%` to **`78.3%`** (+6.1%), **but** degraded quantized throughput on RTX 3050 (`30.42` vs `35.35 tok/s` due to `q8_0` KV dequant overhead).
3. **`num_batch=128` (`C1`) and `ctx=1024` (`B`):** Modestly improved `4B` speed (`37.30` / `38.46 tok/s`, offload `74.5%` / `76.2%`), still nowhere near real-time `1.7B` (`120.81 tok/s`).
4. **System RAM Floor Warning:** During sustained `4B` `voice_ext` runs, free system RAM dropped as low as **`0.69 GB`** (out of `15.68 GB` host RAM), confirming zero headroom for additional heavy concurrent services alongside Windows apps.
