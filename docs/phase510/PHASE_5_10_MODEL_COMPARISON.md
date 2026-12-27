# OmniPlay – Phase 5.10 Model Comparison Report

**Phase:** Phase 5.10 — Local LLM Benchmarking, Model Selection, Intelligence Improvement and Inference Optimization  
**Date:** 2026-12-28  
**Repository Branch / Commits:** `main` (`bbb49ab`, pushed to `origin/main` ahead of baseline `52c10e5`)  
**Evaluation Artifacts:**
- Raw JSON & summary: [`experiments/phase510/results/summary.json`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/summary.json)
- Comparison CSV: [`experiments/phase510/results/model_comparison.csv`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/model_comparison.csv)
- Per-model raw results: [`experiments/phase510/results/qwen3_1_7b/`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/qwen3_1_7b/)

---

## 1. Candidate Inventory & Licensing Audit

Per strict Phase 5.10 rules, **missing models were NOT downloaded automatically without user approval**. Only `qwen3:1.7b` was installed in local Ollama (`0.40.26`). Candidate `qwen2.5:3b` and `qwen3:4b` are tracked accurately as **`UNVERIFIED`**.

| Model Tag | Local Status | Params / Quant | Disk / Download Size | Context Window | Capabilities | License & Commercial Terms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`qwen3:1.7b`** (`8f68893c685c`) | **READY (EVALUATED)** | `2.0B` / `Q4_K_M` (`gguf`) | `1,359,293,444 B` (`~1.4 GB`) | `40960` | `completion`, `tools`, `thinking` (`default: true`, disabled via `think=false`) | **Apache-2.0** (Commercial friendly: **Yes**) |
| **`qwen2.5:3b`** | **UNVERIFIED (NOT INSTALLED)** | `~3.09B` / `Q4_K_M` | `~1.9 GB` est. download | `32768` | Native tool calling (`think` not used) | **Qwen Research License Agreement (Non-Commercial ONLY)** |
| **`qwen3:4b`** | **UNVERIFIED (NOT INSTALLED)** | `~4.0B` / `Q4_K_M` | `~2.5 GB` est. download | `40960` | `completion`, `tools`, `thinking` | **Apache-2.0** (Commercial friendly: **Yes**) |

> **Important Licensing Finding:** `qwen2.5:3b` carries the **Qwen Research License Agreement**, which restricts commercial use, whereas both `qwen3:1.7b` and `qwen3:4b` are **Apache-2.0**. Commercial or enterprise OmniPlay deployments should avoid `qwen2.5:3b` in any production commercial profile regardless of benchmark speed.

---

## 2. Side-by-Side Candidate Comparison Matrix

All `qwen3:1.7b` values below were measured directly on local hardware using isolated databases, synthetic test data, frozen BGE-small RAG passages, and the Northstar Robotics mock API. Because `qwen2.5:3b` and `qwen3:4b` are not installed locally, every metric for those two candidates is strictly **`UNVERIFIED`**.

| Evaluation Metric | Weight | `qwen3:1.7b` (**Measured**) | `qwen2.5:3b` | `qwen3:4b` |
| :--- | :---: | :---: | :---: | :---: |
| **Evaluation Status** | — | **`EVALUATED`** | `UNVERIFIED` | `UNVERIFIED` |
| **Raw TTFT Median / P95 (`num_ctx=2048`, 90 streaming runs)** | — | **`0.0623s` / `0.0995s`** | `UNVERIFIED` | `UNVERIFIED` |
| **Raw Total Median / P95 (100 runs)** | — | **`0.3378s` / `1.0303s`** | `UNVERIFIED` | `UNVERIFIED` |
| **Raw Generation Speed Median / P95** | — | **`97.06` / `120.33 tok/s`** | `UNVERIFIED` | `UNVERIFIED` |
| **Conversational Intelligence (`conversation_40.json`, 40 cases)** | `15%` | **`92.50%` (`37/40`)** | `UNVERIFIED` | `UNVERIFIED` |
| **Tool Dev (`50` cases) Task Pass / Tool Selection** | `25%` (blended) | **`94.00%` / `96.00%`** | `UNVERIFIED` | `UNVERIFIED` |
| **Tool Held-Out (`20` cases) Task Pass / Tool Selection** | `25%` (blended) | **`90.00%` / `95.00%`** | `UNVERIFIED` | `UNVERIFIED` |
| **10-Scenario Integration Assertion Pass Rate** | `25%` (blended) | **`83.33%`** (`9/11` bool + `[200, 429]`) | `UNVERIFIED` | `UNVERIFIED` |
| **Valid Argument Rate / Unconfirmed Side Effects** | Mandatory Gate | **`100.0%` / `0`** | `UNVERIFIED` | `UNVERIFIED` |
| **RAG Answer Quality (`rag_25.json`, 25 cases) / Unans Rejection** | `15%` | **`84.00%` (`21/25`) / `80.0%`** | `UNVERIFIED` | `UNVERIFIED` |
| **Hindi / Hinglish Overall (`hindi_hinglish_18.json`, 18 cases)** | `10%` | **`88.89%` (`16/18`)** *(text only)* | `UNVERIFIED` | `UNVERIFIED` |
| **Voice Pipeline Condition A First Audio Median / P95 (Battery)** | `20%` | **`9.1900s` / `9.4863s`** *(TTS `8.27s` on battery; Phase 5.9 AC: `0.9870s`)* | `UNVERIFIED` | `UNVERIFIED` |
| **Peak VRAM / Ollama GPU Offload** | `10%` | **`1717 MiB` / `100.0%`** | `UNVERIFIED` | `UNVERIFIED` |
| **Runtime Stability Errors & Negative Metrics** | `5%` | **`0` / `0`** (`100.0`) | `UNVERIFIED` | `UNVERIFIED` |
| **Eligible Under Mandatory Gates** | Gate | **`True`** | `False` (`UNVERIFIED`) | `False` (`UNVERIFIED`) |
| **Normalized Weighted Score (0–100)** | **`100%`** | **`72.78 / 100`** | `UNVERIFIED` | `UNVERIFIED` |

> **Why `qwen3:1.7b` Received `0.0/100` on the Voice Latency Subscore in `summary.json`:**  
> During Task 10 voice execution (`task-3347`), the laptop ran **on battery (`62% -> 52%`, `ac_plugged=false`)** with only `0.60–2.93 GB` free system RAM. Consequently, CPU Kokoro ONNX took `8.2729s` median to synthesize the first chunk (raising total Condition A `first_audio_sent_s` median to `9.1900s`), whereas `qwen3:1.7b` itself responded in **`0.0742s` TTFT / `0.5508s` total** (`100%` GPU offload). On AC power during Phase 5.9 (`ws_e2e_p59.json`), the identical `qwen3:1.7b` + Kokoro ONNX pipeline achieved **`0.9870s` median speech-end-to-first-audio-sent** (`84.2` equivalent latency subscore -> ~`89.6/100` total score).

---

## 3. Observed Qualitative Strengths & Failure Modes of `qwen3:1.7b`

### Verified Strengths
- **Fast, 100% GPU-Resident Inference:** `100%` GPU offload at `num_ctx=1024` (`1377 MiB`), `2048` (`1491 MiB`), and `4096` (`1717 MiB`), leaving **`>2.2 GB` VRAM margin** for CUDA Faster Whisper (`base.en`).
- **Strong Single-Turn & Guarded Tool Execution:** `96.0%` tool selection on Dev (`50`), `95.0%` on Held-out (`20`), `100.0%` schema-valid arguments, `100.0%` no-tool restraint (`0%` unnecessary tool calls), `0` unconfirmed side effects, and `100%` hallucination-guard compliance (`0.0%` failure rate on identity/missing-info/unsupported categories in `conversation_40.json`).
- **Voice Multi-Turn & Confirmation Preservation:** `100%` memory recall in voice Condition E (`memory_recall_ok=True`) and `100%` safe booking gating in Condition F (`pending_created=True`, `zero_side_effect_before_confirm=True`, `confirmed_single_booking=True`).

### Documented Failure Modes (Why Higher-Intelligence Candidates Remain Valuable)
1. **Secondary Tool Skipping Under Multi-Intent or Prior RAG Turns:** Skipped `calculate` in `d41_mt_calc_after_kb` (`1800 * 3`) and skipped `get_order_status` in `d45_rag_plus_order`, `h18_comb_rag_ord`, and `s7_rag_plus_tool` after answering RAG policy context.
2. **Hinglish / Devanagari Hindi Tool Skipping (`m05_hinglish_calc_749`, `m14_hindi_deva_math`):** Computed math inline in LaTeX text instead of calling the `calculate` tool (`0.8889` Hinglish, `0.8571` Hindi overall pass rate).
3. **Out-of-Domain Rejection Formatting (`r17_irrelevant_pizza`):** Included cooking suggestions when rejecting an out-of-scope Northstar query (`unknown_rejection_rate = 80.0%`, `4/5`), plus phrased `"I couldn't find..."` instead of using retrieved refund-packaging details on `r06_refund_packaging`.
4. **Pure Arithmetic & Bare Identity Phrasing Without Guard Helpers:** Failed `c25_date_leap` (2100 leap-year check), bare `c02_identity_self`/`h01_greet` phrasing, and bare arithmetic/identity prompts in Task 12 (`opt_identity`, `opt_reasoning`: `3/9` pass).
5. **Upstream Voice STT Entity Error (`NR-1001` -> `"NR-101"`):** Faster Whisper `base.en` transcribed spoken `"NR-1001"` as `"NR-101"` in Conditions C/D/E; `qwen3:1.7b` accurately passed `"NR-101"` to `get_order_status` on Turn 1–2 and truthfully reported `HTTP 404` without fabricating status, then avoided re-invoking the failing call on repeated identical turns in the same session.
