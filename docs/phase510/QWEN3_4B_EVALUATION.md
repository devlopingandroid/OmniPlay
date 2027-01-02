# Phase 5.10 Extension — Qwen3 4B Evaluation Report

**Date:** January 2, 2027  
**Repository / Branch / HEAD:** `OmniPlay` (`main @ eca32e8`, Alembic `834461ffc6ef`)  
**Evaluation Power State:** AC Power Connected (`ac_plugged=True`)

## 1. Verified Model Manifest (`ollama pull qwen3:4b`)

From [qwen3_4b_manifest.json](../../experiments/phase510/ext/results/qwen3_4b_manifest.json) (`ollama_version: 0.40.26`):

| Field | Measured Value |
| :--- | :--- |
| Tag | `qwen3:4b` |
| Size | `2,497,293,931` bytes (`2.5 GB`) |
| SHA-256 Digest | `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` |
| Parameters | `4.0B` (`4,022,468,096`) |
| Quantization | `Q4_K_M` (`gguf`, `qwen3` family) |
| Finetune Variant | **`Thinking`** (`general.finetune="Thinking"`; Qwen3-4B-Thinking-2507 lineage) |
| Capabilities | `completion`, `tools`, `thinking` |
| License | `apache-2.0` |
| Native Max Context / Embedding Dim | `262,144` / `2560` |

*Baseline preserved:* `qwen3:1.7b` (`1,359,293,444` bytes / `1.4 GB`, digest `8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7`, `Q4_K_M`, `apache-2.0`) remained untouched. No unapproved models (`qwen2.5:3b`, additional Whisper/embedding models) were pulled.

---

## 2. Critical Behavioural Root Cause Discovered

The pulled `qwen3:4b` tag uses the **`Thinking`** finetune. Even when OmniPlay passes `"think": False` to Ollama `/api/chat`:

1. **Untagged Chain-of-Thought Leakage into `message.content`:** Across raw LLM (`raw_llm.json`), conversation (`conversation.json`), RAG (`rag.json`), multilingual (`multilingual.json`), and live WebSocket voice (`voice_ext.json`), `qwen3:4b` regularly emitted internal planning prose directly into `content` (e.g., `'Okay, the user said "Hello Ava, good morning!" So I need to respond as Ava...'` or `'Okay, the user is asking about the price... Let me check the untrusted knowledge evidence provided...'`).
2. **Token-Budget Exhaustion Before Final Answer:** Because agent responses are capped at concise spoken limits (`max_tokens=140`), internal reasoning consumed most or all of the token budget before reaching a concise spoken reply or a structured `tool_calls` block.
3. **Consequent Latency & Inactivity Timeouts:** At `34.43 tok/s` (`ctx=2048`), ~140+ verbose reasoning tokens generated up to `~40.79 s` of Kokoro speech synthesis (recorded in `B_rag`), triggering `WS_INACTIVITY_TIMEOUT_SECONDS=30.0` (`inactivity_timeout`) or `45.0 s` turn timeouts in WebSocket voice conditions.

---

## 3. Measured Standalone & Pipeline Performance (AC Power)

### Raw LLM (`raw_llm.json` — 100 samples, `ctx=2048`, 0 HTTP errors)
- **Cold load (`cold_load_total_s` / Ollama load):** `7.2251 s` / `6.9478 s`
- **Warm ping:** `0.1515 s`
- **Warm TTFT (`n=90`):** median `0.0702 s`, mean `0.0775 s`, P95 `0.1324 s` (`min=0.0452 s`, `max=0.2765 s`)
- **Total generation latency (`n=100`):** median `2.3193 s`, mean `2.4048 s`, P95 `4.1470 s`
- **Decode throughput (`n=100`):** median **`34.425 tok/s`**, mean `34.34 tok/s`, P95 `35.19 tok/s`
- **Context sweep (`1024 / 2048 / 4096`):**
  - `num_ctx=1024`: `37.56 tok/s`, `2461 MiB` VRAM, **`76.2%` GPU offload** (`total_s=10.3482 s`)
  - `num_ctx=2048`: `34.38 tok/s`, `2437 MiB` VRAM, **`72.2%` GPU offload** (`total_s=9.7565 s`)
  - `num_ctx=4096`: `30.07 tok/s`, `2451 MiB` VRAM, **`66.2%` GPU offload** (`total_s=9.9500 s`)

### Downstream Quality & Eligibility
- **Conversation (40 cases):** `27/40` (`67.5%`), wall `182.93 s`, hallucination guard failures `0` (`0/3` on `concise_responses`, `0/2` on `natural_spoken` due to leaked CoT verbosity and `"your name is"` in `c02_identity_self`).
- **RAG (25 frozen cases):** `17/25` (`68.0%`), unknown rejection `20.0%` (`1/5` over `4` `missing_knowledge` + `1` `irrelevant` — specifically `0/4` `missing_knowledge` + `1/1` `irrelevant`, plus `0/1` `security`, `0/1` `kb_plus_calc`, `0/1` `kb_plus_tool`, `0/1` `kb_vs_tool`), median latency `5.4799 s` (P95 `5.7436 s`).
- **Multilingual text orchestration (18 cases):** `10/18` (`55.56%`; Hindi `57.14%`, Hinglish `44.44%`), median latency `7.1645 s` (P95 `16.452 s`).
- **Tool Calling:** Dev `19/50` (`38.0%`, median decision latency `6.9628 s`), Heldout `9/20` (`45.0%`, median `6.9557 s`), `50/50` blended selection `41.5%` (`28/70 = 40.00%` sample-weighted), Integration `4/10` (`s4_builtin`, `s5_ext_read`, `s6_confirm_flow`, `s7_rag_plus_tool`, `s8_multi_intent`, `s9_unk_ord_safe` failed), **`confirmation_workflow_correct=False`**, **`unconfirmed_side_effects=0`**.
- **Voice WebSocket (`voice_ext.json`, `cuda/int8_float16`, `ctx=2048`):**
  - Peak VRAM `2619 MiB` (`1344 MiB` free), min available RAM `0.69 GB`, min/avg GPU offload `72.2%`, peak temp `74.0°C`, peak power `84.36 W`.
  - Condition pass rates (**`18/54` = `33.3%` total OK; `36/54` = `66.7%` failed**): `A_normal 0/10`, `B_rag 7/10` (1st audio median `4.0325 s`, total `18.6776 s`), `C_tools 0/10`, `D_rag_and_tools 0/10`, `E_multi_turn 0/3`, `F_confirmation 1/1` (`0` WS failed, `pending_created=False`), `G_long_context 5/5` (`4.3395 s`), `I_consecutive 5/5` (`3.8169 s`).
- **Weighted Score & Eligibility:** `42.39 / 100`, **`eligible = False`** (disqualified on `confirmation_workflow_correct=False`, derived `unauthorized_executions=1` penalty in `report_generator.py` due to non-functioning confirmation workflow, though `unconfirmed_side_effects=0`).

## 4. Verdict on `qwen3:4b`

**NOT viable for OmniPlay production replacement.** On `4 GB` VRAM + `16 GB` RAM, `qwen3:4b` (`Thinking`) spills `21.7%–33.8%` of layers off GPU (`66.2%–78.3%` offload), drops throughput `-71.8%` (`34.43` vs `121.91 tok/s`), leaks thinking reasoning into TTS audio, fails tool calling (`41.5%` blended / `40.00%` sample-weighted) and confirmation workflows, and causes severe WebSocket voice timeouts (`36/54` failed) under default `30 s` inactivity settings.
