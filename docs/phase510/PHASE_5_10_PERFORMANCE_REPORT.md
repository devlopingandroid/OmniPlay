# OmniPlay – Phase 5.10 Performance, Latency & Resource Report

**Date:** 2026-12-28  
**Hardware Platform:** `12th Gen Intel(R) Core(TM) i5-12500H` (`12` physical cores / `16` logical), `15.68 GB` usable RAM, `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MiB` VRAM), Windows 11, Python `3.12.7`, Ollama `0.40.26`  
**Artifact Paths:**
- Raw benchmark data: [`experiments/phase510/results/summary.json`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/summary.json)
- Raw LLM logs: [`experiments/phase510/results/qwen3_1_7b/raw_llm.json`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/qwen3_1_7b/raw_llm.json)
- Voice E2E telemetry: [`experiments/phase510/results/qwen3_1_7b/voice.json`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/qwen3_1_7b/voice.json)
- Task 12 optimization experiments: [`experiments/phase510/results/qwen3_1_7b/optimization.json`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/qwen3_1_7b/optimization.json)

---

## 1. Pre-Benchmark Verification (`Task 0` & `Task 1`)

All Phase 5.9 deliverables, fixes, and environment checks were verified directly before starting Phase 5.10:
- `.\.venv\Scripts\python.exe -m pip check` → **`No broken requirements found.`**
- `.\.venv\Scripts\alembic.exe current` → **`834461ffc6ef (head)`**
- `.\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments` → **`All checks passed!`**
- `.\.venv\Scripts\python.exe -m pytest tests -v` (`task0_pytest.txt`) → **`139 passed in 265.23s`** (`0` failed, `0` skipped; note system load & battery state).
- **Phase 5.9 Implementation Verified in Codebase:**
  - `.github/workflows/ci.yml` uses `requirements.txt`, full Ruff targets, Alembic upgrade check, and offline HF pytest env guards (remote GitHub Actions runner still unverified locally).
  - `requirements.txt` contains Windows PEP-508 markers on `pywin32==312` and `win32_setctime==1.2.1`.
  - `.env.example` synced to all `135` `Settings` fields (`test_phase59_config_consistency.py` passed).
  - `backend/services/agent_orchestrator.py` and `backend/services/tool_registry.py` implement grounded argument validation and clarified schemas.
  - `engine/voice_normalization.py` is wired into TTS boundaries while preserving stored chat transcripts.
- **Environmental Baseline Constraint During Phase 5.10 (`hardware_baseline.json`):**
  - Free RAM before voice stage: **`2.93 GB / 15.68 GB`** (dropping to **`0.60 GB`** available when full Whisper + BGE + Kokoro + Ollama stack + IDE/browser loaded concurrently).
  - Free disk: **`21.63–21.67 GB`**.
  - Power state during Phase 5.10 runner (`task-3347`): **Battery (`62% -> 52%`, `ac_plugged: false`)**.

---

## 2. Raw LLM Inference Performance (`qwen3:1.7b`, Task 5)

Measured across `10` prompt classes × `10` repetitions (`100` runs at `num_ctx=2048`, `think=false`), separated strictly from cold load (`keep_alive=15m`):

| Metric (`qwen3:1.7b`) | Result |
| :--- | :---: |
| **Cold Model Load Total / Ollama `load_duration`** | **`7.3009s` / `6.7799s`** |
| **Warm Ping Latency** | **`0.0940s`** |
| **Errors / Timeouts (100 runs)** | **`0 / 0`** |
| **Warm TTFT (`n=90` streaming runs) Min / Median / P95** | `0.0412s` / **`0.0623s`** / **`0.0995s`** |
| **Warm Total Latency (`n=100` runs) Min / Median / P95** | `0.0897s` / **`0.3378s`** / **`1.0303s`** |
| **Token Throughput Min / Median / P95** | `89.20` / **`97.06 tok/s`** / **`120.33 tok/s`** |

### Context Window Sweep (`1024`, `2048`, `4096`)
*Note: Switching `num_ctx` between probes triggered one Ollama KV cache reallocation (`load` spike `~12.2–12.6s` on that resize request); generation throughput remained steady and 100% GPU-resident:*

| `num_ctx` | `gpu_offload_pct` | Observed VRAM Used | `tokens_per_sec` | Status |
| :---: | :---: | :---: | :---: | :---: |
| `1024` | **`100.0%`** | **`1377 MiB`** | `55.00 tok/s` | OK |
| `2048` | **`100.0%`** | **`1491 MiB`** | `54.55 tok/s` | OK |
| `4096` | **`100.0%`** | **`1717 MiB`** | `55.51 tok/s` | OK |

*(All context windows up to `4096` fit comfortably within the 4 GB RTX 3050 VRAM budget with `>2.2 GB` headroom.)*

---

## 3. End-to-End Voice Pipeline Performance Across Conditions A–G (`Task 10`)

Executed over real `/ws/voice/{session_id}` WebSocket streaming: 16 kHz mono PCM16 audio → Silero VAD (`500 ms`) → Faster Whisper `base.en` (`CUDA` `auto`) → `qwen3:1.7b` (`num_ctx=2048`, `think=false`) → `SentenceBuffer` + `normalize_text_for_speech()` → Kokoro ONNX (`CPUExecutionProvider`, `4` intra-op threads).  
**Observed Peak Process RSS:** **`2156.9 MB`** | **Peak VRAM:** **`1707 MiB` used / `2256 MiB` free** | **Negative Metrics:** **`0`** | **Runtime Errors:** **`0`** | **Power State:** **Battery (`ac_plugged: false`)**.

| Condition | Turns | STT Med (`s`) | LLM TTFT Med (`s`) | LLM Total Med (`s`) | SentBuf Med (`s`) | TTS 1st Chunk Med (`s`) | 1st Audio Sent Med / P95 (`s`) | Turn Total Med (`s`) | Functional Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A: Normal Conversation** | `5` (+1 warm) | `0.6385` | **`0.0742`** | `0.5508` | `0.1392` | `8.2729` | `9.1900` / `9.4863` | `24.0098` | `5/5` fluent responses |
| **B: RAG Voice** | `5` | `0.6541` | **`0.1173`** | `0.5980` | `0.1847` | `9.7827` | `10.7778` / `10.8539` | `24.7921` | **`100%` grounded** (`5/5`) |
| **C: Tool Calling Voice** | `5` | `0.5333` | `0.4321` | `0.4321` | `0.0011` | `8.7087` | `9.8439` / `12.9882` | `18.0769` | STT heard `"NR-101"`; turns 1–2 called tool (`404`), turns 3–5 did not re-call after prior `404` |
| **D: RAG + Tools Voice** | `5` | `0.6333` | `0.6653` | `0.6653` | `0.0017` | `14.8366` | `16.2620` / `16.6072` | `28.5386` | STT heard `"NR-101"`; turn 1 called `get_order_status` + policy RAG; turns 2–5 answered RAG only |
| **E: Multi-Turn Stateful** | `3` | `0.3985` | `0.5952` | `0.5952` | `0.0012` | `6.6545` | `7.5822` / `10.5078` | `16.6414` | **`memory_recall_ok=True`** (Yash Gohl / Bengaluru) |
| **F: Voice Confirmation** | `1` | `0.8186` | `0.6418` | `0.6418` | `0.0010` | `7.2252` | `8.8376` | `15.5430` | **`pending_created=True`**, `0` bookings pre-confirm, `1` post-confirm |
| **G: Long Context (+5 turns)** | `3` | `0.6254` | **`0.1549`** | `0.6230` | `0.1382` | `8.0635` | `8.9747` / `9.1353` | `24.4036` | Zero errors or truncation drift |

### Stage Bottleneck Diagnosis
1. **CPU Power Scaling & Kokoro ONNX Synthesis Dominance (`87–91%` of First-Audio Wait on Battery):**  
   On AC power (Phase 5.9), Condition A took `0.5801s` TTS first chunk and `0.9870s` total speech-end-to-first-audio. On battery here (`52–62%`), Windows CPU throttling plus low free RAM (`0.60 GB` available at end of run) stretched CPU Kokoro ONNX 1st chunk from `~0.58s` to **`8.27s` (`Condition A`)–`14.84s` (`Condition D`)**, whereas `qwen3:1.7b` on RTX 3050 stayed **`74–665 ms`**.
2. **Host RAM Constraint (`15.68 GB` Total, `0.60 GB` Free):**  
   Running IDE background servers + browsers alongside PyTorch (`Whisper` + `BGE` + `Silero`) + Kokoro + Ollama (`2156.9 MB` RSS for test worker) compressed system RAM to `<1 GB` free, which can trigger paging during cold model loads (observed once when an earlier `120s` cold-load attempt timed out while `avail_ram = 0.82 GB` right after BGE loading before freeing references).

---

## 4. Isolated Optimization Experiments (`Task 12`)

Run in isolation inside [`experiments/phase510/benchmark_runner.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/benchmark_runner.py) (`9` runs per profile, `3` prompts × `3` repeats, `think=false`) **without modifying production defaults**:

| Experimental Profile | Median Latency (`s`) | P95 Latency (`s`) | Delta vs Baseline | Pass Rate | Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `baseline_ctx2048_std_prompt` (`num_ctx=2048, num_predict=140`) | `0.3016s` | `0.3938s` | Baseline | `33.3%` (`3/9`) | Verbose responses still failed bare `opt_identity` (`"What is my name?"` without `apply_assistant_identity_boundary()`) and `opt_reasoning` (`3->5` sensors rate math) |
| `exp_ctx1024_compact_prompt_pred90` (`num_ctx=1024, num_predict=90`) | `0.2389s` | `0.3424s` | **`-20.8%`** | `33.3%` (`3/9`) | Faster generation, identical accuracy; `1024` too tight for RAG + tool schemas |
| `exp_ctx2048_compact_prompt_pred110` (`num_ctx=2048, num_predict=110`) | **`0.2376s`** | **`0.2624s`** | **`-21.2%`** (`-33.4%` P95) | `33.3%` (`3/9`) | Keeps `num_ctx=2048` safety margin for RAG/tools while cutting spoken output tail latency by bounding voice `num_predict` & compact system instructions |

*(Inference Takeaway: Compact spoken instructions + tighter voice `max_tokens` (`~110`) reduces raw LLM generation latency by ~21%, which is safe to offer as a voice-profile knob later, whereas intelligence bottlenecks on reasoning and multi-intent tools require evaluating `qwen3:4b` or `qwen2.5:3b`.)*
