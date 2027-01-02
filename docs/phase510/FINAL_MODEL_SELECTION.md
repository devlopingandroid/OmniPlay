# Phase 5.10 Extension — Final Model Selection Verdict

**Decision:** **KEEP `qwen3:1.7b` as OmniPlay's default production LLM across all profiles. REJECT `qwen3:4b` (`Thinking-2507` Q4_K_M).**

## Scorecard Summary (`ext_summary.json`)

| Candidate LLM | Eligibility | Weighted Score | Tool Selection (Blended) | Task Completion (Blended) | Conversation (`40`) | RAG (`25`) | Voice Errors (`54` WS turns) | GPU Offload % |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`qwen3:1.7b`** (AC) | **Eligible (`True`)** | **`79.28 / 100`** | **`95.5%`** *(67/70 weighted: 95.71%)* | **`90.43%`** | **`95.0%`** | **`84.0%`** | **`0 / 54` (`0.0%`)** | **`100.0%`** (`1845 MiB` peak) |
| **`qwen3:4b`** (AC) | **Disqualified (`False`)** | `42.39 / 100` | `41.5%` *(28/70 weighted: 40.00%)* | `43.80%` | `67.5%` | `68.0%` | **`36 / 54` (`66.7%` fails; `18/54` OK)** | `72.2%` (`2619 MiB` peak) |

## Disqualification & Selection Evidence
1. **Safety & Confirmation Gate (`qwen3:4b` Disqualified):** `qwen3:4b` failed `confirmation_workflow_correct` (`s6_confirm_flow=False`, `F_confirmation pending_created=False`) and failed `0/8` builtin tool selections because it spent generation budget on internal thinking text (`~7.0 s`/call). Even though backend enforcement prevented actual unconfirmed side-effect execution (`unconfirmed_side_effects=0`), broken tool/confirmation triggering violates OmniPlay's core agent requirements.
2. **Thinking-Mode Regression in `qwen3:4b`:** The official `qwen3:4b` tag on Ollama (`0.40.26`, digest `359d7dd4...`) is a `Thinking` finetune that still emits untagged internal reasoning directly into `message.content` when `think=False` is passed, violating voice brevity (`0/3` `concise_responses`, `0/2` `natural_spoken`) and producing up to `40.79 s` of unwanted spoken monologue.
3. **VRAM Residency & Throughput:** On RTX 3050 (`4096 MiB`), `qwen3:1.7b` stays `100.0%` GPU-resident alongside Whisper CUDA (`int8_float16`) and delivers **`121.91 tok/s`** (`0.0585 s` warm TTFT), whereas `qwen3:4b` spills `27.8%` to host RAM (`72.2%` offload at `ctx=2048`), dropping throughput `-71.8%` to `34.43 tok/s`.
4. **Remaining Target Gaps for `qwen3:1.7b` (Honestly Reported):**
   - Weighted score is `79.28` (`0` critical failures, `100%` runtime stability in voice suite).
   - End-to-end Cond A 1st-audio latency (`4.7982 s` median, `P95 4.9812 s`) exceeds the aggressive `2–3 s` stretch target primarily because **Kokoro ONNX standalone 1st-chunk TTS takes `~4.19 s`** on longer opening clauses (`Cond I` shorter phrasing achieved `2.0441 s`!).
   - Composite RAG+Tool turns (`d45`, `h18`, `s7`), post-KB mental arithmetic (`d41`), Hindi/Hinglish calculator routing (`m05`, `m14`), and unknown-ID refusal after HTTP tool failure (`s9_unk_ord_safe`) remain open prompt/orchestration optimization items for a future phase or an explicit non-thinking Instruct model evaluation.
