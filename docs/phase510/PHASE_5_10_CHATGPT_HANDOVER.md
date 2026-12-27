# OmniPlay – Phase 5.10 Technical Handover Summary

**Date:** 2026-12-28  
**Project:** OmniPlay – Open Voice AI Platform (`C:\Users\hp\voice-ai-platform`)  
**Branch / Remote:** `main` (`origin/main`, pushed commits `1aa5c78` and `bbb49ab`)  
**Alembic Head:** `834461ffc6ef` (unchanged)  
**Phase 5.10 Status:** **Evaluation harness complete, `qwen3:1.7b` full multi-stage evaluation complete; `qwen2.5:3b` & `qwen3:4b` pending explicit user download approval (`~4.4 GB` total).**

---

## 1. Completed Milestones & Git State

- **Git Commits Pushed (`origin/main` before `23:55` on `2026-12-27`):**
  1. `1aa5c78` — *Phase 5.9: stabilize orchestration, CI config parity, and voice normalization* (CI fix, Windows PEP-508 markers, `.env.example` parity, orchestrator guardrails, `engine/voice_normalization.py`, 4 new Phase 5.9 test suites, Phase 5.9 reports).
  2. `bbb49ab` — *Phase 5.10: add local LLM benchmark harness, datasets, and audit docs* (`docs/audit/*`, reusable `experiments/phase510/` suite & JSON datasets).
- **Local Uncommitted Phase 5.10 Outputs (`experiments/phase510/results/`, `docs/phase510/`, `audio_cache/`):** Measured raw artifacts + Markdown comparison/performance/selection/handover reports (no production model defaults altered).

---

## 2. Architecture & Reusable Phase 5.10 Evaluation Modules

Located under [`experiments/phase510/`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/):
- [`model_registry.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/model_registry.py): Live Ollama `/api/tags`, `/api/show`, license tracking (`Apache-2.0` vs Qwen Non-Commercial), sequential unload (`keep_alive=0`).
- [`resource_monitor.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/resource_monitor.py): `nvidia-smi` VRAM polling, `/api/ps` GPU offload %, RAM/disk/battery snapshots, distribution stats (`min/max/mean/median/p95/stdev`).
- [`scoring.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/scoring.py): Weighted scoring (`25%` tools, `15%` conv, `15%` RAG, `20%` voice latency, `10%` memory/HW, `10%` Hindi/Hinglish, `5%` stability) + hard zero-compromise safety/OOM gates.
- [`latency_evaluator.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/latency_evaluator.py): Cold vs warm Ollama streaming TTFT, tok/s, and `num_ctx=1024/2048/4096` VRAM sweep.
- [`conversation_evaluator.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/conversation_evaluator.py): 40-case conversational suite (`datasets/conversation_40.json`).
- [`rag_evaluator.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/rag_evaluator.py): 25-case answer-generation suite (`datasets/rag_25.json`) using frozen BGE-small chunks (`frozen_rag_25.json`).
- [`multilingual_evaluator.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/multilingual_evaluator.py): 18-case English/Devanagari Hindi/Roman Hindi/Hinglish orchestration eval (`datasets/hindi_hinglish_18.json`).
- [`tool_evaluator.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/tool_evaluator.py): Isolated Northstar mock server running 50 dev + 20 held-out + 10-scenario matrix + confirmation security audit.
- [`voice_evaluator.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/voice_evaluator.py): Full `/ws/voice/{session_id}` audio streaming across Conditions A–G with non-blocking WebSocket receive timeout protection.
- [`benchmark_runner.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/benchmark_runner.py) & [`report_generator.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/report_generator.py): Unified `--resume` CLI runner, Task 12 optimization experiments, `summary.json`, and `model_comparison.csv`.

---

## 3. Verified `qwen3:1.7b` Benchmark Snapshot

- **Tests:** `139 passed` (`pip check` clean, `alembic current` = `834461ffc6ef`, `ruff check` clean).
- **Raw Inference (`100` runs, `ctx=2048`):** `0` errors; cold `7.3009s`, warm TTFT median **`0.0623s`**, total median **`0.3378s`**, **`97.06 tok/s`** median, `1717 MiB` peak VRAM @ `ctx=4096` (`100%` GPU).
- **Accuracy:** Conversation **`92.5%` (`37/40`, `0` hallucination guard failures)**; Tool Dev **`94.0%` pass / `96.0%` tool selection**; Held-Out **`90.0%` pass / `95.0%` tool selection**; Integration **`83.33%`**; Confirmation workflow **`100%`** (`0` unconfirmed side effects); RAG **`84.0%` (`21/25`)**; Hindi/Hinglish text **`88.89%` (`16/18`)**.
- **Voice E2E (Battery `62%->52%`, `ac_plugged=false`):** `0` errors, `0` negative metrics, peak VRAM `1707 MiB`, LLM TTFT `0.0742s` (Cond A)–`0.6653s` (Cond D), Kokoro ONNX 1st chunk `8.27s` on battery vs `0.58s` on AC power in Phase 5.9, Cond E memory `True`, Cond F booking confirm `True`.
- **Weighted Score:** **`72.78 / 100`** (`eligible=True`; penalized by battery TTS latency).

---

## 4. Exact Next Steps After Receiving Download Approval

1. **If user approves downloading `qwen3:4b` (and optionally `qwen2.5:3b`):**
   ```powershell
   ollama pull qwen3:4b
   # optional research baseline (Non-Commercial): ollama pull qwen2.5:3b
   .\.venv\Scripts\python.exe -u experiments\phase510\benchmark_runner.py --models qwen3:1.7b qwen2.5:3b qwen3:4b --raw-runs 10 --voice-turns 5 --resume
   ```
   *(Ensure AC power is plugged in and background memory consumers are closed so voice latency comparisons reflect non-throttled hardware.)*
2. Regenerate Phase 5.10 comparison reports with real `qwen3:4b` (and `qwen2.5:3b`) numbers and finalize any `high_intelligence` profile update before proceeding to Phase 6.
