# Phase 5.10 Extension — Continuous 30-Minute Stability Test Report

**Source Artifact:** [stability_30m_qwen3_4b.json](../../experiments/phase510/ext/results/vram_and_tuning/stability_30m_qwen3_4b.json)  
**Condition:** Uninterrupted continuous WebSocket voice workload (`qwen3:4b`, `ctx=2048`, Whisper `base.en` `cuda/int8_float16`, Kokoro ONNX `intra=4`, `WS_INACTIVITY_TIMEOUT_SECONDS=120.0`, AC power connected).  
*(Note: An earlier stability attempt before pausing was cleanly excluded; this report reflects strictly the uninterrupted `1819.03 s` final run `task-3902`.)*

## 1. Execution Summary

| Metric | Measured Value |
| :--- | :--- |
| Actual Continuous Elapsed Duration | **`1,819.03 s` (`30m 19.03s`, target `1800.0 s`)** |
| Total Real Voice Turns Completed | **`77`** (`13` normal, `13` RAG, `13` tools, `13` combo, `13` multi-turn, `12` confirm booking cycles) |
| Total Turn Failures / Timeouts / Aborts | **`0` / `0` / `None`** (`100.0%` loop survival once production `120 s` WS inactivity timeout applied) |
| Peak GPU VRAM Used | `2,607 MiB` (`1,356 MiB` min free of `4,096 MiB`) |
| GPU Offload Pct (Min / Avg) | `72.2%` / `72.2%` (constant `27.8%` host RAM spill) |
| Peak GPU Temperature / Power Draw | **`74.0°C`** (safely below `87.0°C` safety cutoff) / **`97.6 W`** |
| Min Available Host RAM | `1.62 GB` (peak Python RSS `2,026.7 MB`) |
| Host CPU Utilization (`n=1330` 1 Hz samples) | Mean `40.64%`, Median `32.8%`, P95 `67.3%`, Max `88.0%` |

## 2. First 5 Minutes vs Last 5 Minutes Drift Analysis

| Window Metric | First 5 Minutes (`n=11` turns) | Last 5 Minutes (`n=13` turns) | Drift Assessment |
| :--- | :--- | :--- | :--- |
| Failures | `0` | `0` | Zero degradation / zero OOM |
| VRAM Used (Median / Max) | `2525.0` / `2527.0 MiB` | `2543.0` / `2543.0 MiB` | `+18 MiB` (`+0.7%`) steady plateau |
| LLM TTFT Median / P95 | `7.1132 s` / `9.5004 s` | `7.0610 s` / `7.1963 s` | No thermal slowdown (`-0.05 s`) |
| TTS 1st Chunk Median | `1.2807 s` | `0.8151 s` | Normal variance |
| **1st Audio Sent Median / P95** | **`8.6786 s` / `13.0455 s`** | **`8.2620 s` / `9.3897 s`** | **Thermally stable (`-0.42 s`)** |

## 3. Stability vs Latency Findings
1. **Hardware & Memory Stability Passed:** With production `WS_INACTIVITY_TIMEOUT_SECONDS=120.0` and clean session lifecycle closure (`POST /sessions/{id}/end`), the `RTX 3050 (4 GB)` and `i5-12500H` sustained 30+ minutes at `<= 74.0°C` with zero VRAM leaks (`2525 -> 2543 MiB` plateau) and zero CUDA OOMs.
2. **Infrastructure Defect Uncovered Earlier (`task-3845`):** When the test fixture originally used `30.0 s` `WS_INACTIVITY_TIMEOUT_SECONDS`, `qwen3:4b`'s long spoken thinking monologues (`~40 s` TTS) triggered `inactivity_timeout` while server inference still held `ModelManager`'s semaphore (`capacity_exceeded`) and active WS slots (`max 4` -> `WebSocketDisconnect 1013` on turn 16).
3. **Why Latency Remained High (`~8.26–8.68 s` 1st Audio):** Even without thermal throttling, `qwen3:4b`'s partial GPU offload (`72.2%`) and multi-second chain-of-thought preamble kept median TTFT around **`~7.06–7.11 s`** across mixed RAG/tool turns — unsuitable for conversational voice (`2–3 s` target).
