# OmniPlay — Current Verified Status Report

**Audit & Verification Date:** `2026-12-30`  
**Repository Directory:** `c:\Users\hp\voice-ai-platform`  
**Git Branch / HEAD:** `main` @ `367dce3` (`origin/main` synchronized; working tree clean prior to creating `docs/handover/`)  
**Database Alembic Revision:** `834461ffc6ef (head)` (`8` migrations)

---

## 1. Live Check & Regression Verification (`2026-12-30` on `HEAD 367dce3`)

All static, schema, dependency, and test commands below were executed directly against unmodified application source code on `2026-12-30`:

| Verification Check | Command Run | Observed Result |
| :--- | :--- | :--- |
| **Dependency Integrity** | `.\.venv\Scripts\python.exe -m pip check` | **PASS** — `No broken requirements found.` |
| **Database Schema State** | `.\.venv\Scripts\alembic.exe current` | **PASS** — `834461ffc6ef (head)` |
| **Linter (All Python Packages)** | `.\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments` | **PASS** — `All checks passed!` |
| **Full Automated Test Suite** | `.\.venv\Scripts\python.exe -m pytest tests -q --tb=short` | **PASS** — **`139 passed in 242.36s` (`0` failed, `0` skipped)** |
| **Git Synchronization** | `git status --short --branch` | **CLEAN** — `## main...origin/main` (`42` total commits) |

> **Comparison vs Historical Baseline:**  
> - Phase 5.8 recorded baseline (`52c10e5`): `129 passed in 85.10s`.  
> - Phase 5.9 (`1aa5c78`) added **+10** deterministic regression tests across 4 new test files (`test_phase59_config_consistency.py`, `test_phase59_confirmation.py`, `test_phase59_orchestration.py`, `test_phase59_voice_normalization.py`).  
> - Current `HEAD` (`367dce3`): **`139 passed` (`0` failed, `0` skipped)** (`242.36s` runtime note: laptop tested on current environment load).

---

## 2. Historical Benchmark Comparison (Phase 5.8 -> Phase 5.9 -> Phase 5.10)

Every number below is separated strictly by its exact recorded artifact, model, and power state (`ac_plugged` vs battery):

### 2.1 Voice End-to-End Streaming Benchmarks (Fast Profile: `base.en` + `qwen3:1.7b` + `kokoro-onnx`)

| Metric | Historical Phase 5.8 (`ws_e2e_final.json`) | Phase 5.9 (`docs/phase59/results/final/ws_e2e_p59.json`, AC Power) | Phase 5.10 Cond A (`experiments/phase510/results/qwen3_1_7b/voice.json`, **Battery 62%->52%**) |
| :--- | :---: | :---: | :---: |
| **Warm Turns** | `5` | `5` (+1 warm) | `5` (+1 warm) |
| **STT Inference Median (P95)** | `1.3301s` | **`0.2785s`** (`0.3157s`) | `0.6385s` (`0.6735s`) |
| **LLM TTFT Median** | `0.0588s` | **`0.0679s`** | **`0.0742s`** |
| **LLM Total Median** | `0.5687s` | **`0.4475s`** | `0.5508s` |
| **SentenceBuffer Delay Median** | `0.0157s` | `0.0102s` | `0.1392s` |
| **Kokoro ONNX TTS 1st Chunk Median** | `1.5329s` | **`0.5801s`** | `8.2729s` *(CPU battery throttling + `0.6 GB` free RAM)* |
| **Speech-End -> 1st Audio Sent Median (P95)** | `2.9653s` | **`0.9870s` (`P95: 1.0049s`)** | `9.1900s` (`P95: 9.4863s`) |
| **Server Turn Total Median** | `17.7283s` | **`4.4397s`** | `24.0098s` |
| **Negative Duration Metrics** | `0` | **`0`** | **`0`** |

> **Critical Engineering Takeaway:** On identical weights (`qwen3:1.7b` @ `100%` GPU offload, `1707 MiB` peak VRAM), LLM generation stays **`74–665 ms`**. Voice turnaround degradation from `0.987s` (Phase 5.9 AC) to `9.19s` (Phase 5.10 Battery) came from **CPU-bound Kokoro ONNX throttled on battery + low free host RAM (`0.60 GB` available)**, NOT from LLM inference.

### 2.2 Orchestration, RAG, Multilingual & Raw LLM Benchmarks (`qwen3:1.7b`)

| Benchmark Track | Historical Phase 5.8 (`step8` / `orch`) | Phase 5.9 (`docs/phase59/results/final/`) | Phase 5.10 (`experiments/phase510/results/qwen3_1_7b/`) |
| :--- | :---: | :---: | :---: |
| **Raw LLM (`100` runs, `ctx=2048`)** | — | — | Cold `7.3009s`, Warm ping `0.0940s`, TTFT med **`0.0623s`** (`P95: 0.0995s`), Total med **`0.3378s`**, **`97.06 tok/s`**, `0` errors |
| **Context Sweep (`1024/2048/4096`)** | — | — | All `100%` GPU offload (`1377` / `1491` / `1717 MiB` VRAM) |
| **Conversation Suite (`conversation_40.json`)** | — | — | **`92.5%` (`37/40`)**, **`0`** hallucination-guard failures |
| **Tool Eval Dev (`50` cases)** | `90.0–92.0%` pass | **`96.0%` pass / `96.0%` sel (`48/50`)** | **`94.0%` pass / `96.0%` sel (`47/50`)**, `0` unconfirmed side effects |
| **Tool Eval Held-Out (`20` cases)** | `80.0%` pass (`90%` sel) | **`90.0–95.0%` pass / `95.0%` sel** | **`90.0%` pass / `95.0%` sel (`18/20`)**, `0` unconfirmed side effects |
| **10-Scenario Integration Matrix** | Failed `s4`, `s6`, `s7`, `s9_unk` | **`9/11` bool + `[200, 429]`** (`s4` & `s6` FIXED; `s7`, `s9_unk` still failing in chained RAG) | **`9/11` bool + `[200, 429]`** (`83.33%`; confirmation audit `100%`) |
| **RAG Answer Eval (`25` frozen-BGE cases)** | `100%` (`11/11`) | `90.91%` (`10/11`); `Recall@1/3/MRR = 1.000` (`14.1 ms` med) | **`84.0%` (`21/25`)**, unknown rejection `80.0%` (`4/5`) |
| **Hindi / Hinglish (Text/Orch Only, `18` cases)** | — | — | **`88.89%` (`16/18`)** (Hindi `85.71%`, Hinglish `88.89%`) |
| **Confirmation Workflow Audit** | `9/9` security checks | Verified E2E + `test_phase59_confirmation.py` | **`100%`** (`single_confirm`, `dup 409`, `expired 409`, voice Cond F `pending_created=True`) |

### 2.3 Phase 5.10 Model Candidates Status

| Candidate | Status | License | Weighted Score |
| :--- | :--- | :--- | :---: |
| **`qwen3:1.7b`** | **`EVALUATED` (Current Default)** | `Apache-2.0` | **`72.78 / 100`** (`eligible=True`; `0.0/100` latency score due to battery Kokoro run) |
| **`qwen2.5:3b`** | **`UNVERIFIED (NOT INSTALLED)`** | Qwen Research License (**Non-Commercial**) | `UNVERIFIED` (~`1.9 GB` download not approved/pulled) |
| **`qwen3:4b`** | **`UNVERIFIED (NOT INSTALLED)`** | `Apache-2.0` | `UNVERIFIED` (~`2.5 GB` download not approved/pulled) |

---

## 3. Working vs Incomplete / Unverified Feature Matrix

- **Verified Working End-to-End (Mocked Tests + Real Local Models):**
  - Multi-tenant JWT + Argon2id + Refresh token rotation + API keys + Swagger `Authorize`.
  - Agent CRUD, immutable `sessions.snapshot_*`, deterministic `messages` ordering, SSE `/chat/stream`.
  - Document upload -> `IngestionManager` -> `pypdf`/UTF-8 -> chunking -> `BAAI/bge-small-en-v1.5` SQLite `float32_le` BLOBs -> exact cosine + lexical hybrid RAG + prompt injection fences.
  - Native Ollama tool calling, 5 AST-safe builtins, Fernet credentials, pinned-IP SSRF HTTP/Webhooks, single-use human confirmations.
  - Real-time WS voice loop (`WS /ws/voice/{session_id}`) with TTS-only text normalization and `turn_id` metrics.
- **Verified Partial / Limited:**
  - `qwen3:1.7b` multi-intent RAG+Tool chaining (`s7_rag_plus_tool`), multi-step arithmetic without `calculate` tool (`m05`, `m14`, `d41`), and noisy-session `NR-9999` recall (`s9_unk_ord_safe`).
  - STT Whisper `base.en` accuracy on hyphenated IDs (`NR-1001` -> `"NR-101"` observed in synthetic voice Conditions C/D/E) and Hindi/multilingual TTS (Kokoro lacks complete Hindi voice synthesis; `base.en` is English-only).
- **Missing / Unverified:**
  - `qwen2.5:3b` and `qwen3:4b` benchmarks (`UNVERIFIED`, awaiting user download approval).
  - Live remote GitHub Actions CI run (`UNVERIFIED` locally).
  - Automated Playwright / Chrome mic E2E playground verification (`UNVERIFIED`).
  - Root `LICENSE` file, Docker/Compose packaging, PostgreSQL/Redis distributed state, full-duplex barge-in/AEC, scanned PDF OCR, multi-page React admin dashboard, telephony/SIP.
