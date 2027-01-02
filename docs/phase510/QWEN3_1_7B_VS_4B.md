# Phase 5.10 Extension — Matched AC-Powered `qwen3:1.7b` vs `qwen3:4b` Comparison

**Source Artifacts:** [ext_summary.json](../../experiments/phase510/ext/results/ext_summary.json), [model_1_7b_vs_4b.csv](../../experiments/phase510/ext/results/model_1_7b_vs_4b.csv)  
**Test Conditions:** Identical Windows 11 laptop on AC power (`ac_plugged=True`), Ollama `0.40.26`, `num_ctx=2048`, `think=False`, Whisper `base.en` (`cuda`, `int8_float16`), Kokoro ONNX (`intra_op=4`, `CPUExecutionProvider`), isolated SQLite + `northstar_mock_api`.

## Side-by-Side Comparison Table

| Dimension | `qwen3:1.7b` (AC Matched) | `qwen3:4b` (AC Matched) | Delta (`4B` vs `1.7B`) |
| :--- | :--- | :--- | :--- |
| Model Size / Quantization | `1.4 GB` (`Q4_K_M`) | `2.5 GB` (`Q4_K_M`, `Thinking`) | `+1.1 GB` (`+83.7%`) |
| Raw Cold Ollama Load | `3.5318 s` (`3.8291 s` total) | `6.9478 s` (`7.2251 s` total) | `+3.4160 s` (`+96.7%` slower) |
| Raw Warm TTFT Median / P95 | `0.0585 s` / `0.0871 s` | `0.0702 s` / `0.1324 s` | `+0.0117 s` (`+20.0%`) |
| Raw Decode Throughput Median | **`121.91 tok/s`** (`P95 140.15`) | `34.43 tok/s` (`P95 35.19`) | **`-87.485 tok/s` (`-71.76%`)** |
| Raw Total Latency Median (`100` runs) | `0.2647 s` (`P95 0.8181 s`) | `2.3193 s` (`P95 4.1470 s`) | `+2.0546 s` (`+776%`) |
| GPU Offload Pct (Voice) | **`100.0%`** (fully resident) | `72.2%` (`27.8%` RAM spill) | **`-27.8%`** |
| Peak VRAM (Voice) | `1827 MiB` (`1845 MiB` @ `ctx=4096`) | `2619 MiB` | `+774 MiB` (`+41.95%` vs peak sweep) |
| Min Available System RAM | `1.23 GB` | `0.69 GB` | `-0.54 GB` (tight headroom) |
| Peak GPU Temp / Power | `65.0°C` / `69.9 W` | `74.0°C` / `84.36 W` | `+9.0°C` / `+14.46 W` |
| Conversation Pass (`40` cases) | **`95.0%`** (`38/40`, `17.12 s`) | `67.5%` (`27/40`, `182.93 s`) | **`-27.5 pts` (`-28.95%`)** |
| RAG Accuracy (`25` frozen) | **`84.0%`** (`21/25`, med `0.3188 s`) | `68.0%` (`17/25`, med `5.4799 s`) | **`-16.0 pts` (`-19.05%`)** |
| Unknown Rejection Rate (RAG, `5` unanswerable) | **`80.0%`** (`4/5`: `4/4` missing, `0/1` irrel) | `20.0%` (`1/5`: `0/4` missing, `1/1` irrel) | `-60.0 pts` |
| Hindi / Hinglish Pass (`18` cases) | `85.71%` / `88.89%` (`88.89%` all) | `57.14%` / `44.44%` (`55.56%` all) | `-28.57` / `-44.45 pts` |
| Dev Tool Selection / Pass (`50`) | **`96.0%`** (`48/50`, dec med `0.4039 s`) | `38.0%` (`19/50`, dec med `6.9628 s`) | **`-58.0 pts`** (`17.2×` slower decision) |
| Heldout Tool Selection / Pass (`20`) | `95.0%` sel (`19/20`) / `90.0%` pass (`18/20`) | `45.0%` sel (`9/20`) / `45.0%` pass (`9/20`) | `-50.0 pts` sel |
| Blended Tool Selection / Task Comp | **`95.5%`** *(50/50 split; `67/70` = `95.71%` weighted)* / **`90.43%`** | `41.5%` *(50/50 split; `28/70` = `40.00%` weighted)* / `43.8%` | `-54.0` / `-46.63 pts` |
| Integration Scenarios (`s1..s10`) | **`8/10`** (`workflow_correct=True`) | `4/10` (`workflow_correct=False`) | Lost `s4, s5, s6, s8` |
| Voice Condition A (`10` reps) | **`10/10`**, 1stAudio med `4.7982 s` (`P95 4.9812 s`) | `0/10` (`45s turn_timeout`) | Disqualified |
| Voice Condition B RAG (`10` reps) | **`10/10`** (`100%` grounded), 1stAudio `6.5302 s` | `7/10` (`70%` grounded), `4.0325 s`* | `3` WS `inactivity_timeout` |
| Voice Condition C Tools (`10` reps) | **`10/10`**, 1stAudio med `4.0124 s` | `0/10` (`inactivity_timeout`) | Failed |
| Voice Condition D Combo (`10` reps) | **`10/10`**, 1stAudio med `8.2039 s` | `0/10` (`inactivity_timeout`) | Failed |
| Voice Condition E Multi-turn (`3`) | **`3/3`** (`memory_recall_ok=True`) | `0/3` (`inactivity_timeout`) | Failed |
| Voice Condition F Confirm (`1`) | **`1/1`** (`confirmed_single_booking=True`) | `1/1` (`pending_created=False`) | Workflow broken |
| Voice Error / Timeout Rate (Voice) | **`0.0%`** (`54/54` WS turns OK) | **`66.7%`** (`36/54` failed; `18/54` OK; `23.38%` overall scorer rate) | Regression |
| **Eligibility & Weighted Score** | **`True` / `79.28`** | **`False` / `42.39`** | **`-36.89` (`-46.53%`)** |

*\*`qwen3:4b` Condition B `4.0325 s` applies only to the `7` non-timed-out runs, while speaking verbose chain-of-thought up to `40.79 s` audio duration per turn.*

## Summary Finding
On AC power, **`qwen3:1.7b` improves substantially over its earlier battery-throttled baseline** (`121.91 tok/s` vs `97.06 tok/s`, Conversation `95.0%` vs `92.5%`, `0/54` WebSocket failures). Conversely, **`qwen3:4b` (`Thinking`) loses on every single quality, latency, VRAM residency, and reliability dimension**, scoring `42.39` (ineligible) vs `79.28` (`qwen3:1.7b`, eligible).
