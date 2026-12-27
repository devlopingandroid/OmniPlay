# OmniPlay – Phase 5.10 Model Selection & Download Approval Recommendation

**Date:** 2026-12-28  
**Current Production Default LLM:** `qwen3:1.7b` (`Apache-2.0`, `Q4_K_M`, `think=false`, `num_ctx=2048`)  
**Decision Status:** **KEEP `qwen3:1.7b` AS CURRENT DEFAULT; NO UNAPPROVED DOWNLOADS OR PRODUCTION PROMOTION PERFORMED.**

---

## 1. Decision Summary

Because **`qwen2.5:3b`** and **`qwen3:4b`** are **not installed locally** and Phase 5.10 mandates explicit user approval prior to downloading multi-gigabyte weights, **neither model has been benchmarked or promoted**.

Based strictly on observed Phase 5.10 measurements (`summary.json`):
- **`qwen3:1.7b` remains the verified, eligible, Apache-2.0 production default (`72.78 / 100` under battery Conditions A–G; `0` unauthorized/unconfirmed side effects; `1717 MiB` peak VRAM at `ctx=4096`; `97.06 tok/s` median throughput).**
- **Primary Remaining Bottlenecks Warranting Candidate Evaluation:**
  1. Multi-intent / RAG+Tool chaining (`s7_rag_plus_tool`, `d45_rag_plus_order`, `h18_comb_rag_ord`, `d41_mt_calc_after_kb`) and Hinglish/Hindi math tool invocation (`m05_hinglish_calc_749`, `m14_hindi_deva_math`) on `1.7B` weights.
  2. Standalone latency bottleneck during real-time voice sessions on this machine is **CPU Kokoro ONNX + battery throttling + host RAM pressure** (`8.27s` on battery vs `0.58s` on AC), NOT `qwen3:1.7b` (`0.07s` TTFT).
- **Licensing Disqualification Note for Commercial Profiles:** `qwen2.5:3b` uses the **Qwen Research License Agreement (Non-Commercial)**. Even if benchmarked as an academic reference, **`qwen3:4b` (`Apache-2.0`)** is the primary commercial-safe candidate upgrade to benchmark next.

---

## 2. Combined Model Download Approval Request (Tasks 2 & 13)

To complete true apples-to-apples multi-model benchmarking on this machine, approval is requested to pull the following two un-installed Ollama candidates sequentially:

| Model Tag | Purpose in Comparison | Estimated Download Size | Expected Quant / VRAM Footprint (`ctx=2048`) | License | Hardware Fit Assessment (RTX 3050 `4096 MiB` VRAM + `16 GB` RAM) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`qwen2.5:3b`** | Non-thinking 3B baseline for speed vs tool accuracy | **`~1.9 GB`** | `Q4_K_M`, ~`2.2–2.6 GB` VRAM | Qwen Research License (**Non-Commercial**) | Expected to fit mostly/fully in VRAM alongside `qwen` context `2048`, though tight alongside CUDA Whisper (`~0.5–0.8 GB`) — exact offload/VRAM **UNVERIFIED until pulled** |
| **`qwen3:4b`** | Primary **Apache-2.0** intelligence upgrade (`think=false`) | **`~2.5 GB`** | `Q4_K_M` / `Q4_0`, ~`2.8–3.3 GB` VRAM | **Apache-2.0** (Commercial OK) | Tight fit on 4 GB VRAM when CUDA Whisper is also loaded — may partially offload to system RAM (`free RAM ~2.9–3.4 GB` under idle load); **UNVERIFIED until pulled** |

- **Total Combined Download Size:** **`~4.4 GB`**
- **Current Available Free Disk Space (`C:\`):** **`21.63–21.94 GB`** (leaves `>17 GB` free after both pulls)
- **Operational Safety Precaution Before Pulling:** Close unnecessary browser/IDE background memory hogs so free system RAM is `>= 4 GB` before running `experiments/phase510/benchmark_runner.py --resume` across `qwen2.5:3b` and `qwen3:4b` **one model at a time** (`unload_ollama_model` enforced between candidates).

---

## 3. Proposed Future Configurable Profile Architecture (Task 14)

Once candidate weights are approved and benchmarked, OmniPlay's existing `MODEL_PROFILES` in [`backend/core/profiles.py`](file:///c:/Users/hp/voice-ai-platform/backend/core/profiles.py) cleanly supports extending profiles **without breaking existing `fast`, `balanced`, `high_accuracy`, or `custom` snapshots**:

| Proposed Profile ID | STT (`device`) | LLM (`think=false`, `ctx`) | TTS | Primary Use Case & Hardware Target | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`fast`** *(existing default)* | `base.en` (`auto`, `beam=1`) | **`qwen3:1.7b`** (`ctx=2048`) | Kokoro ONNX (`intra_op=4`) | Lowest latency English voice assistant (`<1s` first audio on AC) | **VERIFIED** |
| **`balanced`** *(existing)* | `base.en` (`auto`, `beam=1`) | **`qwen3:1.7b`** (`ctx=2048`) | Kokoro PyTorch | PyTorch TTS fallback profile | **VERIFIED** |
| **`high_accuracy`** *(existing)* | `small` (`auto`, `beam=3`) | **`qwen3:1.7b`** (`ctx=2048`) | Kokoro ONNX | Multilingual STT (`small`) + Apache-2.0 LLM | **VERIFIED** |
| **`high_intelligence`** *(future candidate)* | `base.en` or `small` | **`qwen3:4b`** (`ctx=2048`) *(pending approval & eval)* | Kokoro ONNX | Complex multi-tool + RAG + Hinglish accuracy when VRAM/RAM allows | **`UNVERIFIED`** |
| **`low_resource`** *(future candidate)* | `tiny.en` or `base.en` (`cpu int8`) | **`qwen3:1.7b`** (`ctx=1024`, `max_tokens=110`) | Kokoro ONNX | Minimal RAM/VRAM edge profile (`1377 MiB` LLM VRAM) | Partially tested (`ctx=1024` sweep + Task 12); `tiny.en` not re-benchmarked in Phase 5.10 |

> **Recommendation on Upstream STT Entity Accuracy (`NR-1001` -> `"NR-101"`):**  
> Even a smarter 4B LLM cannot fix `get_order_status("NR-101")` if Whisper `base.en` mis-transcribes `"NR-1001"`. After Phase 5.10 model selection is finalized, configuring domain `vocabulary_hints` or upgrading English STT (`small.en` under `high_accuracy`/`high_intelligence`) should be evaluated specifically on order IDs and Indian proper nouns.
