# OmniPlay – Phase 5.9 Completion Report

**Phase:** Phase 5.9 — Repository Stabilization, Bug Fixes, AI Orchestration Reliability and Regression Hardening  
**Completion Date:** 2026-12-25  
**Base Commit / Branch:** `main` at `52c10e5` (`origin/main`; zero Git commits or pushes executed during Phase 5.9)  
**Alembic Revision:** `834461ffc6ef (head)` (unchanged; zero schema breaks)  
**Overall Phase 5.9 Status:** **COMPLETE (with documented `qwen3:1.7b` model limits and unverified remote GitHub Actions CI run)**

---

## 1. Executive Summary

Phase 5.9 stabilized OmniPlay's CI pipeline, configuration parity, third-party license documentation, real-model tool orchestration reliability, and spoken TTS response normalization without replacing the local `qwen3:1.7b` LLM, introducing paid APIs, downloading weights, or breaking existing REST/WebSocket/database contracts:

- **Automated Test Suite:** Expanded from **`129` passing baseline tests** (`84.21s`, battery) to **`139` passing tests** (`58.32s`, AC power; `+10` new deterministic Phase 5.9 regression tests across 4 new test files, `0` failed, `0` skipped).
- **Static & Environment Checks:** `pip check` clean, `ruff check backend engine alembic tests load_tests experiments` clean, `alembic current` at `834461ffc6ef (head)`, `git diff --check` clean.
- **Orchestration Reliability (`qwen3:1.7b`, 70-case evaluation):**
  - Dev set (50 cases): improved from **`86.0%` pass / `88.0%` tool selection** (`43/50`) to **`96.0%` pass / `96.0%` tool selection** (`48/50`), `0` unconfirmed side effects.
  - Held-out set (20 cases): improved from **`80.0%` pass / `85.0%` tool selection** (`16/20`) to **`90.0–95.0%` pass / `95.0%` tool selection** (`18–19/20`), `0` unconfirmed side effects.
- **Voice Latency (Real E2E WebSocket Fast Profile, 5 warm turns, AC power):** **`0.9870s` median (`1.0049s` P95)** speech-end to first audio sent with `0` negative telemetry metrics.
- **RAG Retrieval Preservation (20 runs, 15 queries):** `Recall@1 = 1.000`, `Recall@3 = 1.000`, `MRR = 1.000`, `unknown_rejection_rate = 1.000`, uncached retrieval `14.1 ms` median.

---

## 2. Baseline Project State (`Task 0`)

Recorded prior to editing any files:
- **Git Branch & HEAD:** `main` at `52c10e5`, untracked `docs/audit/` (prior audit deliverables), clean tracked files.
- **Python / Runtime:** `Python 3.12.7` in `.venv`, `pip check` clean, `alembic current` at `834461ffc6ef (head)`, `ruff check` clean.
- **Automated Tests:** `129 passed in 84.21s` (`docs/phase59/results/baseline/pytest_baseline.txt`).
- **Local Hardware & Services:** `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MiB VRAM, driver `610.91`), `Ollama` with `qwen3:1.7b` (`1.4 GB`), initially on battery (`56%`).
- **Pre-Fix 70-Case Real `qwen3:1.7b` Baseline (`docs/phase59/results/baseline/orch_baseline_p59.json`):** Dev `43/50` (`86.0%` pass, `88.0%` tool selection), Held-out `16/20` (`80.0%` pass, `85.0%` tool selection), `0` unconfirmed side effects.

---

## 3. Root Causes Identified (`Task 4`)

Direct reproduction against real `qwen3:1.7b` (`docs/phase59/results/baseline/task4_failure_diag.json`, `orch_baseline_p59.json`) and repository inspection uncovered both **evaluation harness defects** and **application/orchestration defects**:

1. **Evaluation Harness `/reset` Endpoint Mismatch & Session Bleed:**
   - `experiments/phase58_benchmark.py` (line 1277) and the legacy `step8` runner called `POST http://127.0.0.1:8001/reset` instead of `northstar_mock_api.py`'s actual endpoint `POST /records/reset` (`404` silently ignored), leaving prior synthetic bookings behind. Additionally, the legacy `step8` matrix had `10` scenarios containing `12` individual assertion keys (9 boolean keys + 1 sorted status pair + 2 multi-assertion scenarios 9 & 10) and reused noisy multi-turn RAG sessions across unrelated tool tasks.
2. **CI Workflow & Dependency Drift (`.github/workflows/ci.yml`, `requirements.txt`):**
   - `ci.yml` maintained a stale manual `pip install` subset omitting 7 required packages (`kokoro-onnx`, `onnxruntime`, `sentence-transformers`, `transformers`, `cryptography`, `pypdf`, `jsonschema`) and omitted `alembic` and `experiments` from Ruff checks. Meanwhile `requirements.txt` contained Windows-only pins (`pywin32==312`, `win32_setctime==1.2.1`) without `; sys_platform == "win32"` markers.
3. **`.env.example` & Documentation Drift:**
   - `Settings` had `135` fields while `.env.example` had only `128` entries (missing `EMBEDDING_MODEL_REVISION`, `EMBEDDING_QUERY_INSTRUCTION`, `KNOWLEDGE_MIN_MEANINGFUL_CHARS`, `RATE_LIMIT_MAX_BUCKETS`, `REFRESH_COOKIE_NAME`, `TRUST_PROXY_HEADERS`, `VAD_MIN_SPEECH_MS`) plus stale values (`STT_DEVICE=cpu`, `TTS_ONNX_INTRA_OP_THREADS=8`, `RETRIEVAL_SIMILARITY_THRESHOLD=0.50`).
4. **Fabricated Default Dates, Order IDs & Placeholder Names (`agent_orchestrator.py`):**
   - Without grounded argument verification, `qwen3:1.7b` invented `2023-10-15` (pretraining cutoff default), `2026-12-24` (after injecting today's UTC date), `'NR-1001'` (when asked "Can you help me track an order later?"), and `'User'`/`'Unknown'` when user messages omitted required parameters. Conversely, naming literal `'NR-1001'` as an "example ID" in system rules caused Qwen to hesitate when users explicitly supplied `NR-1001`/`NR-1002`.
5. **Booking vs. Availability & Schema Clarity (`tool_registry.py`, `agent_orchestrator.py`):**
   - Missing property descriptions caused `qwen3:1.7b` to occasionally merge JSON schema keys (`'value from_unit to_unit'`), `celsius`/`fahrenheit` phrases with `'degrees ...'` lacked unit aliases, and Qwen frequently invoked `check_availability` instead of `create_appointment` or promised booking confirmation in text without invoking the tool.
6. **Assistant Identity Self-Identification (`context_manager.py`):**
   - When asked `"Good morning! Who am I speaking with?"`, Qwen answered `"Northstar Robotics"` instead of stating its assistant name (`Ava`) because `_IDENTITY_RULE_SUFFIX` did not explicitly cover `"Who am I speaking with?"`.
7. **TTS Speech Formatting Artifacts (`engine/text_buffer.py`, voice services):**
   - Markdown lists/bold, raw `<tool_call>`/JSON snippets, URLs, `₹749/month`, `%`, and LaTeX math like `$90$` or `$ 347 \times 829 $` were sent unnormalized to Kokoro TTS and could split mid-`$...$` inside `SentenceBuffer`.

---

## 4. Changes Implemented & Files Created / Modified

### Files Created
1. `engine/voice_normalization.py` — Zero-dependency `normalize_text_for_speech()` distinguishing `$90$` LaTeX math from `$90` / `₹749/month` currency, expanding `%` & rates, stripping Markdown/code blocks/URLs/raw tool syntax, preserving negatives/decimals/times/IDs (`NR-1001`, `14:00`).
2. `docs/licensing/THIRD_PARTY_LICENSE_INVENTORY.md` — Verified `.venv` package metadata & upstream AI model weight license inventory with explicit `GPL-3.0-or-later` review notes (`phonemizer`, `eSpeak NG`) while leaving root `LICENSE` pending owner choice.
3. `experiments/phase59_benchmark.py` — Reproducible Phase 5.9 real-model benchmark & integration runner (`orch`, repeated `10-scenario` suite, live Task 6/7 scenarios, `rag`, and 5-turn E2E WS streaming).
4. `tests/test_phase59_orchestration.py` — Orchestration guardrails, ungrounded placeholder interception, `read_only_only` policy isolation, and identity boundary tests (3 tests).
5. `tests/test_phase59_confirmation.py` — Live isolated Northstar HTTP confirmation workflow regression covering rejection, confirm, duplicate 409, expiry, unknown order 404, side-effect timeout `unknown_outcome`, and permission revocation (1 comprehensive E2E test).
6. `tests/test_phase59_voice_normalization.py` — Voice normalizer unit tests, atomic `$...$` `SentenceBuffer` chunk test, and REST `/sessions/{id}/voice` TTS-only normalization test preserving raw stored chat history (3 tests).
7. `tests/test_phase59_config_consistency.py` — Automated drift guard across `Settings`, `.env.example`, `MODEL_PROFILES`, `.github/workflows/ci.yml`, and `requirements.txt` (3 tests).
8. `docs/phase59/PHASE_5_9_COMPLETION_REPORT.md`, `docs/phase59/PHASE_5_9_BENCHMARK_REPORT.md`, `docs/phase59/PHASE_5_9_CHATGPT_HANDOVER.md`, plus raw JSON/txt artifacts in `docs/phase59/results/baseline/` and `docs/phase59/results/final/`.

### Files Modified
1. `.github/workflows/ci.yml` — Uses `requirements.txt` with CPU PyTorch extra-index, pip cache, Ubuntu `libsndfile1` + `espeak-ng`, least-privilege `permissions: contents: read`, full Ruff target scope, Alembic SQLite roundtrip, and offline HF pytest guards. *(Remote execution unverified locally.)*
2. `requirements.txt` — Added `; sys_platform == "win32"` PEP-508 markers only on `pywin32==312` and `win32_setctime==1.2.1` (exact same pinned Windows packages preserved).
3. `.env.example` — Synced all `135/135` `Settings` keys, fixed `STT_DEVICE=auto`, `TTS_ONNX_INTRA_OP_THREADS=4`, `RETRIEVAL_SIMILARITY_THRESHOLD=0.45`, preserved safe placeholders.
4. `backend/services/agent_orchestrator.py` — Dynamic `Current UTC date`, clarified ID-lookup / separate-key / booking-vs-availability rules, and model-agnostic `_detect_ungrounded_placeholder_error` rejecting fabricated past dates, unmentioned dates/orders, and generic placeholders before tool invocation.
5. `backend/services/context_manager.py` — Clarified `_IDENTITY_RULE_SUFFIX` for greeting / `"Who am I speaking with?"` turns while keeping user vs assistant identity separate.
6. `backend/services/tool_registry.py` — Added detailed JSON Schema parameter descriptions on `convert_units`, `search_knowledge_base`, and `demo_check_appointment_slots`, plus natural degree aliases (`"degrees celsius"`, `"degrees fahrenheit"`, `"degrees kelvin"`).
7. `engine/text_buffer.py` — Avoids force-splitting inside open `$...$` math spans cleanly.
8. `backend/services/realtime_voice_service.py`, `backend/services/voice_service.py`, `backend/services/conversation_service.py` — Applied `normalize_text_for_speech()` strictly prior to TTS synthesis while preserving original response text in DB history and client text streams.
9. `README.md` — Synced profile `intra_op=4` and retrieval threshold table `0.45`, and appended Phase 5.9 verification summary without removing any historical documentation.

---

## 5. Architecture Decisions & Verification Summary

- **No Model Replacement / No Keyword Routing:** Preserved `qwen3:1.7b`, `base.en`, `kokoro-onnx`, `BAAI/bge-small-en-v1.5`, and existing schemas/Alembic head (`834461ffc6ef`). Kept `normalize_text_for_speech` separate at the TTS boundary so REST chat/history preserves formatting.
- **Verification Matrix:**
  - `.\.venv\Scripts\python.exe -m pip check` → **PASS** (`No broken requirements found.`)
  - `.\.venv\Scripts\alembic.exe current` → **PASS** (`834461ffc6ef (head)`)
  - `.\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments` → **PASS** (`All checks passed!`)
  - `.\.venv\Scripts\python.exe -m pytest tests -v` → **PASS** (`139 passed in 58.32s`, `0` failed, `0` skipped)
  - `yaml.safe_load` CI check & `.env.example` 135-field parity → **PASS** (remote GitHub Actions runner: **UNVERIFIED**)

---

## 6. Remaining Limitations

1. **Compact 1.7B LLM Constraints (`qwen3:1.7b`):** Multi-turn RAG+tool/order lookups inside noisy multi-turn RAG history (`s7_rag_plus_tool`, `s9_unk_ord_safe` in long sessions), occasional mental-math shortcuts (`d41_mt_calc_after_kb`), and sequential same-session booking immediately after rejecting a prior booking (`Scenario E` same-session retry) remain intermittent limitations of compact 1.7B weights.
2. **Remote GitHub Actions CI:** Fixed and validated locally with YAML parsing and full Windows pytest/lint execution, but remote `ubuntu-latest` execution has not run because pushing to GitHub is restricted during Phase 5.9.
3. **Interactive Browser Playground DOM/Mic:** Backend WS protocol and static assets pass automated tests, while interactive manual Chrome mic capture / UI button flows remain manual verification items.
4. **Root `LICENSE`:** Left pending explicit owner decision (`docs/licensing/THIRD_PARTY_LICENSE_INVENTORY.md` documents third-party GPL-3.0 constraints).
