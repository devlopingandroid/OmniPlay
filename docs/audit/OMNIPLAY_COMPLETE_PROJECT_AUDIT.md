# OmniPlay – Open Voice AI Platform: Complete Technical Project Audit & Context Recovery Report

**Audit Date:** 2026-12-25 (Repository HEAD as of 2026-12-24)  
**Repository Path:** `c:\Users\hp\voice-ai-platform`  
**Audit Scope:** Strict read-only, evidence-based technical inspection of source code, configuration templates, Alembic migrations, Git commit history, experiments, tests, and measured Phase 5.7–5.8 benchmark JSON artifacts.  
**Audit Integrity Statement:** No existing application source files, configuration files, dependencies, databases, AI model weights, or Git branches/commits were modified, upgraded, or executed destructively during this audit. Any claim not directly verified in repository files, environment commands, or saved benchmark artifacts is explicitly marked **UNVERIFIED**.

---

## Table of Contents (Sections 1–26)

1. [Project Identity and Original Vision](#section-1--project-identity-and-original-vision)
2. [Complete Development History](#section-2--complete-development-history)
3. [Current Repository Status](#section-3--current-repository-status)
4. [Complete Technology Stack](#section-4--complete-technology-stack)
5. [Complete Project Folder Structure](#section-5--complete-project-folder-structure)
6. [System Architecture & Component Interactions](#section-6--system-architecture--component-interactions)
7. [Database Schema, Models, and Migrations](#section-7--database-schema-models-and-migrations)
8. [Complete API Surface (REST + WebSocket + SSE)](#section-8--complete-api-surface-rest--websocket--sse)
9. [Real-Time Voice AI Pipeline (End-to-End Trace)](#section-9--real-time-voice-ai-pipeline-end-to-end-trace)
10. [Knowledge Base, Document Ingestion & Local Embeddings](#section-10--knowledge-base-document-ingestion--local-embeddings)
11. [Semantic Retrieval & Real-Time RAG Architecture](#section-11--semantic-retrieval--real-time-rag-architecture)
12. [Tool Calling, Credentials, HTTP/Webhook & Human Confirmation](#section-12--tool-calling-credentials-httpwebhook--human-confirmation)
13. [AI Model Inventory, Profiles & Hardware Fit](#section-13--ai-model-inventory-profiles--hardware-fit)
14. [Frontend / Browser Voice Playground Architecture](#section-14--frontend--browser-voice-playground-architecture)
15. [Security, Authentication, Authorization & Hardening](#section-15--security-authentication-authorization--hardening)
16. [Configuration, Drift Audit & Environment Reference](#section-16--configuration-drift-audit--environment-reference)
17. [Experiments & Benchmark Harness Inventory](#section-17--experiments--benchmark-harness-inventory)
18. [Verified Benchmark Results & Performance Evolution](#section-18--verified-benchmark-results--performance-evolution)
19. [Automated Test Suite, CI & Quality Verification](#section-19--automated-test-suite-ci--quality-verification)
20. [Known Issues, Bugs, Technical Debt & Drift Findings](#section-20--known-issues-bugs-technical-debt--drift-findings)
21. [Deployment, Infrastructure & Operational Readiness](#section-21--deployment-infrastructure--operational-readiness)
22. [Implemented vs Partial vs Experimental vs Missing Feature Matrix](#section-22--implemented-vs-partial-vs-experimental-vs-missing-feature-matrix)
23. [Local Hardware & Performance Constraints Analysis](#section-23--local-hardware--performance-constraints-analysis)
24. [Developer Restart & Safe Operations Guide](#section-24--developer-restart--safe-operations-guide)
25. [Phase 6 Readiness & Architectural Recommendations](#section-25--phase-6-readiness--architectural-recommendations)
26. [Master Project Context Summary Reference](#section-26--master-project-context-summary-reference)

---

## SECTION 1 — PROJECT IDENTITY AND ORIGINAL VISION

### 1.1 Documented Identity
- **Project Name:** **OmniPlay – Open Voice AI Platform** (`APP_NAME="Voice AI Platform"`, `APP_VERSION="0.1.0"` in [config.py](file:///c:/Users/hp/voice-ai-platform/backend/core/config.py#L17-L18), branded `OmniPlay` in [README.md](file:///c:/Users/hp/voice-ai-platform/README.md#L1-L25) and [index.html](file:///c:/Users/hp/voice-ai-platform/frontend/playground/index.html)).
- **Documented Vision ([README.md](file:///c:/Users/hp/voice-ai-platform/README.md#L1-L25)):** An open-source, self-hosted Voice AI Agent Platform inspired by commercial platforms **OmniDimension**, **Vapi**, and **Retell AI**, enabling developers and teams to run low-latency, local-first voice agents (STT + LLM + TTS + VAD + RAG + controlled Tool Calling) without mandatory cloud AI billing.
- **Intended Target Audience:** Applied AI engineers, indie builders, self-hosting teams, and privacy-sensitive startups needing a programmable voice agent backend with custom personas, knowledge grounding, and guarded external API actions.
- **Platform vs Application Classification:** Currently a **lightweight modular monolith platform** combining a reusable local inference package ([engine/](file:///c:/Users/hp/voice-ai-platform/engine/)) with an authenticated multi-tenant FastAPI control & data plane ([backend/](file:///c:/Users/hp/voice-ai-platform/backend/)) and a static developer testing UI ([frontend/playground/](file:///c:/Users/hp/voice-ai-platform/frontend/playground/)).

### 1.2 Relationship to Commercial Platforms (OmniDimension / Vapi / Retell AI)
| Capability Area | Commercial Platforms (Vapi / Retell / OmniDimension) | OmniPlay Current Implementation | Status |
| :--- | :--- | :--- | :--- |
| Custom Agent Personas & Model Config | Managed web dashboard + REST APIs | SQLite `agents` + REST `/api/v1/agents` + immutable `sessions.snapshot_*` | **Implemented** |
| Low-Latency Streaming Voice Turn | WebRTC / Telephony + Cloud STT/LLM/TTS | Authenticated `WS /ws/voice/{session_id}` + Silero VAD + Faster Whisper + Ollama Qwen3 + SentenceBuffer + Kokoro ONNX | **Implemented (Half-Duplex WS)** |
| Knowledge Bases / Document RAG | Managed vector store + retrieval | Local PDF/TXT/MD ingestion (`pypdf`), `BAAI/bge-small-en-v1.5`, SQLite `float32_le` BLOBs + NumPy cosine + lexical boost | **Implemented** |
| Native Function & External API Calling | Webhook/API tools + auth | Ollama native `tools` + AST builtins + Fernet credentials + SSRF-pinned HTTP/Webhook + human confirmation | **Implemented** |
| Telephony / SIP / PSTN Trunks | Built-in Twilio / SIP / WebRTC | Not present in codebase | **Missing (Planned / Future)** |
| Full-Duplex Barge-In & AEC | Cloud/WebRTC acoustic interruption | Half-duplex: server ignores mic frames until `playback_done` or `WS_PLAYBACK_ACK_TIMEOUT_SECONDS` | **Missing (Known Limitation)** |
| SaaS Management Dashboard & Billing | Multi-page React/Next.js dashboard | Developer HTML/JS playground only (`/playground`) + Swagger UI (`/docs`) | **Missing (Planned Phase 6)** |

### 1.3 Open-Source, Self-Hosting, and License Status
- **Self-Hosting Support:** Strong local-first self-hosting. Runs completely offline on consumer laptop hardware (`127.0.0.1:8000` FastAPI + `127.0.0.1:11434` Ollama + local ONNX/HuggingFace caches) once model weights are cached.
- **License & Distribution Finding (CRITICAL AUDIT GAP):** Although [README.md](file:///c:/Users/hp/voice-ai-platform/README.md) calls OmniPlay "open-source" and documents third-party component licenses (`Apache-2.0` for `hexgrad/Kokoro-82M` and `Qwen3-1.7B`, `MIT` for `kokoro-onnx`, `onnxruntime`, `faster-whisper`, and `BAAI/bge-small-en-v1.5`, and **`GPL-3.0`** for `phonemizer` / `eSpeak NG`), **NO repository `LICENSE` file exists** at `c:\Users\hp\voice-ai-platform\`. Redistribution licensing rights for OmniPlay itself are therefore legally unspecified, and copyleft exposure from `phonemizer` / `eSpeak NG` must be evaluated before commercial redistribution.
- **Hardware Reality Check:** Running Whisper + Silero VAD + Ollama Qwen3 1.7B + Kokoro ONNX + BGE-small-en-v1.5 simultaneously on a laptop (`i5-12500H`, 16 GB RAM, RTX 3050 4 GB VRAM) works within ~1.2 GB RSS (with Ollama using ~1.4 GB VRAM separately) for 1 concurrent voice turn (`MAX_CONCURRENT_INFERENCE=1`), but cannot scale to multi-stream concurrent GPU voice workloads without offloading or server-grade GPUs.

---

## SECTION 2 — COMPLETE DEVELOPMENT HISTORY

Reconstruction verified strictly from all **39 Git commits** (`2026-12-11` to `2026-12-24`), Alembic migrations, experiment scripts, test suites, and [README.md](file:///c:/Users/hp/voice-ai-platform/README.md).

### 2.1 Phase Chronology Table

| Phase / Milestone | Dates & Key Commits | Objective & Key Deliverables | Verification & Completion Status |
| :--- | :--- | :--- | :--- |
| **Phase 1 — Local Pipeline Experiments** | 2026-12-11 (`7cffa24` .. `80b519`) | Initial setup, Ollama Qwen streaming TTFT benchmark, Whisper STT amplitude debug, Kokoro TTS synthesis test, continuous mic prototype. | **Completed** (`experiments/test_*.py`, `voice_assistant.py`) |
| **Phase 2 & 3 — Modular `engine/` & Thread Tuning** | 2026-12-11 (`c8338e7` .. `9101fc8`) | Extracted reusable `AudioEngine`, `LLMProvider`, `TTSProvider`, `SentenceBuffer`, `VADProvider`; built `continuous_assistant.py` & `streaming_assistant.py` with CPU thread tuning (`OMP`/`PyTorch`). | **Completed** (`engine/`, `experiments/streaming_assistant.py`) |
| **Phase 4.1–4.4 — Backend Foundation & REST Inference** | 2026-12-12 (`f62386d` .. `2aa9932`) | FastAPI modular monolith, Pydantic `Settings`, SQLite + SQLAlchemy 2.x + Alembic (`ec72d260c02b`), `agents` CRUD, `ModelManager`, REST `/stt`, `/tts`, `/chat`, `/chat/stream` (SSE), `/voice`, `/health/*`, `/models`. | **Completed** (`backend/`, `tests/test_agents.py`, `test_database.py`, `test_inference.py`, `test_model_manager.py`) |
| **Phase 4.5–4.7 — Stateful Sessions, WebSocket & Playground** | 2026-12-12 (`97ed19e`) | Immutable session config snapshots (`f1abeb96c594`), `ContextManager`, `/sessions/*` + `SessionLockManager`, `WS /ws/voice/{session_id}`, `StreamingAudioBuffer`, `realtime_voice_service.py`, browser AudioWorklet playground (`frontend/playground/`). | **Completed** (`test_sessions.py`, `test_conversation.py`, `test_context_manager.py`, `test_websocket.py`, `test_realtime_voice.py`) |
| **Phase 4.8–4.9a — Auth, Security, Rate Limiting & CI** | 2026-12-12 (`0ed120c`) | Users/API keys/Refresh tokens & `owner_id` isolation (`66a32a013e1d`), Argon2id (`pwdlib`), JWT + Swagger `HTTPBearer` & `X-API-Key`, `VoiceTicketManager`, `InMemoryRateLimiter`, `MetricsCollector`, `locustfile.py`, GitHub CI. | **Completed** (`test_auth.py`, `test_authorization.py`, `test_hardening.py`) |
| **Phase 4.9b & Phase 4 Completion — Latency Fix, ONNX & Profiles** | 2026-12-12 (`155dfc7`, `240833d`) | Diagnosed thread/STT/TTS regression, integrated `ONNXTTSProvider` (`kokoro-onnx`), `fast` / `balanced` / `high_accuracy` profiles (`cae679a99cf2`), `vocabulary_hints` (`hotwords`), Whisper hallucination filter, assistant identity boundary. | **Completed** (`engine/tts_onnx.py`, `backend/core/profiles.py`, `test_profiles_and_onnx.py`) |
| **Phases 5.1–5.5 — Knowledge Base, Ingestion, Embeddings & Real-Time RAG** | 2026-12-14 (part of `4a60c43`) | KBs/documents/agent bindings (`dac029e7956b`), `pypdf` + UTF-8 extraction, BGE WordPiece chunking, `BAAI/bge-small-en-v1.5` 384-d `float32_le` SQLite BLOBs (`d8eab9ef88af`), `IngestionManager`, `KnowledgeCache`, `VectorSearchService`, `rag_service.py`, `rag_enabled`/policies (`68fd4aaadc0f`). | **Completed** (`test_knowledge_bases.py`, `test_documents.py`, `test_document_processing.py`, `test_text_chunker.py`, `test_embeddings.py`, `test_ingestion_pipeline.py`, `test_vector_search.py`, `test_retrieval.py`, `test_rag*.py`) |
| **Phases 5.6–5.8 — Tool Calling, Credentials, SSRF & Optimization** | 2026-12-14 (`4a60c43`) | Ollama native tool schemas (`engine/tool_calling.py`), `tools`/`agent_tools`/`tool_credentials`/`tool_executions` (`834461ffc6ef`), 5 AST-safe builtins, `MultiFernet` credentials, pinned-IP SSRF HTTP/Webhooks, single-use atomic human confirmation, Northstar mock QA (`experiments/northstar_mock_api.py`), Phase 5.8 benchmark & tuning (`STT_DEVICE=auto`, ONNX `intra_op=4` + sentence splitting, `RETRIEVAL_SIMILARITY_THRESHOLD=0.45` + lexical boost, schema coercion, secret redaction, `turn_id` metrics). | **Completed (Backend & Benchmarked)** (`test_tools*.py`, `test_http_tools.py`, `test_agent_orchestrator.py`, `test_phase58_hardening.py`) |
| **Post-5.8 Maintenance (Docs & Lint Only)** | 2026-12-15 to 2026-12-24 (`62cf991` .. `52c10e5`) | **NO Phase 6 code implemented.** Five commits after `4a60c43` only edited `README.md` (`62cf991`, `296ba0b`, `e76b774`, `52c10e5`) and fixed Ruff lint warnings in `experiments/phase58_benchmark.py` and `experiments/test_tts.py` (`0cbfa8b`). | **Completed (Current HEAD: `52c10e5`)** |

### 2.2 Verification of Historical Checkpoint (`4a60c43`)
The historical user context stating *"Repository `https://github.com/devlopingandroid/OmniPlay`, Branch `main`, Commit `4a60c43`, Phase `5.8`, Tests: `129 passed`"* is **VERIFIED AS HISTORICALLY ACCURATE**, with the caveat that **five newer commits** (`62cf991`, `296ba0b`, `e76b774`, `0cbfa8b`, `52c10e5`) now sit on top of `4a60c43` in `main`, advancing `HEAD` to `52c10e5` purely for documentation and experiment lint cleanup without modifying `backend/`, `engine/`, `frontend/`, `alembic/`, or `tests/`.

---

## SECTION 3 — CURRENT REPOSITORY STATUS

- **Repository Name:** `OmniPlay` (`c:\Users\hp\voice-ai-platform`)
- **Sanitized Remote URL:** `https://github.com/devlopingandroid/OmniPlay.git` (`origin`)
- **Current Branch & HEAD:** `main` at `52c10e5` (`docs(readme): include pip, alembic, and experiments lint checks`, dated `2026-12-24`)
- **Tracking Status:** `main` tracks `[origin/main]` cleanly.
- **Other Local Branches:** `feature/backend` (`29f034a`), `feature/voice-agent` (`a85e542`) (historical feature branches merged earlier).
- **Working Tree Status (before creating `docs/audit/`):** Completely clean (`git status --short` returned empty). Note: ignored runtime artifacts (`data/`, `models/`, `voiceai.db`, `.env`) remain untouched locally.
- **Total Commits:** **39** commits.
- **`TODO` / `FIXME` / `XXX` Markers:** **0** found across `backend/`, `engine/`, `frontend/`, `tests/`, `experiments/`, `load_tests/`, `alembic/`.

### 3.1 Complete Recent Commits (Last 25 of 39)

| Hash | Date | Author | Commit Summary |
| :--- | :--- | :--- | :--- |
| `52c10e5` | 2026-12-24 | devlopingandroid | `docs(readme): include pip, alembic, and experiments lint checks` |
| `0cbfa8b` | 2026-12-23 | devlopingandroid | `chore(lint,docs): fix README spacing and resolve ruff issues in experiments` |
| `e76b774` | 2026-12-22 | Yash Goel | `Fix formatting in README for Phase 1 description` |
| `296ba0b` | 2026-12-16 | devlopingandroid | `docs(readme): document Phase 5.8 final benchmarks and verification commands` |
| `62cf991` | 2026-12-15 | Yash Goel | `Fix typo in README regarding APIs` |
| `4a60c43` | 2026-12-14 | devlopingandroid | `feat(phase5): complete RAG knowledge base, tool calling, confirmation, and Phase 5.8 optimizations` |
| `240833d` | 2026-12-12 | devlopingandroid | `test(backend): update regression suites and add Phase 4 profile, ONNX TTS, security, and realtime tests` |
| `155dfc7` | 2026-12-12 | devlopingandroid | `feat(models): integrate Fast Mode defaults, Kokoro ONNX runtime, configurable profiles, and STT vocabulary hints` |
| `97ed19e` | 2026-12-12 | devlopingandroid | `feat(realtime,sessions): add persistent sessions, context manager, WebSocket streaming, VAD, and playground UI` |
| `0ed120c` | 2026-12-12 | devlopingandroid | `feat(security,auth): add JWT/API key auth, Swagger security, rate limiting, metrics, load tests, and CI` |
| `2aa9932` | 2026-12-12 | devlopingandroid | `merge: integrate Phase 4 backend platform and AI inference APIs into main` |
| `29f034a` | 2026-12-12 | devlopingandroid | `docs(readme): document Phase 4.1-4.4 backend architecture and APIs` |
| `b4579ac` | 2026-12-12 | devlopingandroid | `test(backend): add database, agent, model manager, and inference pytest suites` |
| `862135b` | 2026-12-12 | devlopingandroid | `feat(inference): add ModelManager, STT/TTS/Chat/Voice APIs, and health checks` |
| `e85bbd2` | 2026-12-12 | devlopingandroid | `feat(engine): add STTProvider and stateless LLM/TTS inference methods` |
| `770e948` | 2026-12-12 | devlopingandroid | `feat(agents): add agent management service, schemas, and REST APIs` |
| `b1ee044` | 2026-12-12 | devlopingandroid | `feat(db): add SQLAlchemy ORM models, database manager, and Alembic migrations` |
| `1138cb4` | 2026-12-12 | devlopingandroid | `feat(backend): initialize FastAPI core settings and model catalogue` |
| `f62386d` | 2026-12-12 | devlopingandroid | `chore(config): update gitignore, env template, pytest config, and dependencies` |
| `9101fc8` | 2026-12-11 | devlopingandroid | `merge: integrate modular engine and streaming voice assistant into main` |
| `a85e542` | 2026-12-11 | devlopingandroid | `feat(streaming): add multi-threaded streaming voice assistant with thread tuning` |
| `0852f7d` | 2026-12-11 | devlopingandroid | `feat(voice-agent): add continuous VAD-triggered local voice assistant` |
| `8fa2790` | 2026-12-11 | devlopingandroid | `test(engine): add Silero VAD, LLM provider, and sentence buffer experiments` |
| `2fb224c` | 2026-12-11 | devlopingandroid | `feat(engine): add modular AudioEngine, LLMProvider, TTSProvider, and SentenceBuffer` |
| `c8338e7` | 2026-12-11 | devlopingandroid | `chore(deps): update requirements with Kokoro TTS, Torch, and VAD stack` |

### 3.2 Codebase Size Metrics (Project-Owned Non-Binary Files)
Excluding `.git`, `.venv`, `data`, `models`, `__pycache__`, `.pytest_cache`, `.ruff_cache`, `*.db`, and `*.wav`, the repository contains **172 project-owned files** totaling **43,079 lines**:

| Area | Files | Lines | Language Breakdown (Repo Total) | Files | Lines |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `backend/` | 86 | 21,628 | Python (`.py`) | 157 | 39,166 |
| `tests/` (31 `test_*.py` = **129** tests + `conftest.py` + `__init__.py`) | 33 | 10,427 | JavaScript (`.js`) | 2 | 1,707 |
| `experiments/` | 18 | 3,760 | Markdown (`.md`) | 1 | 800 |
| `frontend/` | 4 | 2,496 | CSS (`.css`) | 1 | 508 |
| `engine/` | 10 | 2,363 | HTML (`.html`) | 1 | 281 |
| Root config/docs (`.env`, `.env.example`, `.gitignore`, `README.md`, `alembic.ini`, `pyproject.toml`, `pytest.ini`, `requirements.txt`) | 8 | 1,330 | Text (`requirements.txt`) | 1 | 163 |
| `alembic/` | 11 | 903 | INI (`alembic.ini`, `pytest.ini`) | 2 | 152 |
| `load_tests/` | 1 | 114 | YAML (`.github/workflows/ci.yml`) | 1 | 58 |
| `.github/` | 1 | 58 | TOML (`pyproject.toml`) | 1 | 10 |
| **Total** | **172** | **43,079** | Other (`.env*`, `.gitignore`, `README`, `.mako`) | 5 | 234 |

---

## SECTION 4 — COMPLETE TECHNOLOGY STACK

Runtime environment verified inside `.\.venv\Scripts\python.exe`: **Python 3.12.7** (MSC v.1941 64-bit), `pip check` clean (`No broken requirements found.`), Ollama `qwen3:1.7b` (`8f68893c685c`, 1.4 GB), NVIDIA GeForce RTX 3050 Laptop GPU (driver `610.91`, 4096 MiB VRAM).

| Category | Technology | Declared (`requirements.txt`) | Purpose & Usage Location | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Web / API Framework** | FastAPI + Uvicorn | `fastapi==0.167.0` / `uvicorn` (`requirements.txt`) | REST, SSE (`StreamingResponse`), WS, `/playground` static mount ([main.py](file:///c:/Users/hp/voice-ai-platform/backend/main.py)) | **Active** |
| **Config & Validation** | Pydantic v2 & Settings | `pydantic` / `pydantic-settings` | Env settings (`backend/core/config.py`) & strict schemas (`backend/schemas/`) | **Active** |
| **Database & Migrations** | SQLite + SQLAlchemy 2.x + Alembic | `SQLAlchemy==2.1.10`, `alembic==1.20.1` | Sync ORM (`PRAGMA foreign_keys=ON`), 15 tables, 8 migrations ([database.py](file:///c:/Users/hp/voice-ai-platform/backend/core/database.py)) | **Active (Single-Node MVP)** |
| **Auth & Security** | PyJWT + pwdlib (Argon2id) + cryptography | `PyJWT==2.15.1`, `pwdlib==0.4.2`, `argon2-cffi==25.1.0`, `cryptography==51.0.1` | HS256 JWTs, Argon2id hashes, `MultiFernet` tool credentials ([security.py](file:///c:/Users/hp/voice-ai-platform/backend/core/security.py), [credential_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/credential_service.py)) | **Active** |
| **HTTP Client & SSRF Pinning** | `httpx` + `httpcore` + `certifi` | `httpx` / `httpcore` / `certifi` | Persistent Ollama client + `_PinnedIPNetworkBackend` anti-DNS-rebinding client ([http_tool_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/http_tool_service.py)) | **Active** |
| **Speech-to-Text (STT)** | Faster Whisper + CTranslate2 | `faster-whisper==1.2.1`, `ctranslate2==4.9.2` | Local `base.en` / `small` transcription with CUDA `auto`/CPU `int8` fallback ([engine/stt.py](file:///c:/Users/hp/voice-ai-platform/engine/stt.py)) | **Active** |
| **Text-to-Speech (TTS)** | Kokoro ONNX (Primary) + Kokoro PyTorch (Fallback) | `kokoro-onnx==0.6.1`, `onnxruntime==1.32.0`, `kokoro==0.9.4`, `torch==2.15.0` | 24 kHz PCM synthesis; ONNX default (~427 MB RSS), PyTorch fallback for `balanced` profile ([engine/tts_onnx.py](file:///c:/Users/hp/voice-ai-platform/engine/tts_onnx.py), [engine/tts.py](file:///c:/Users/hp/voice-ai-platform/engine/tts.py)) | **Active** |
| **VAD & Audio DSP** | Silero VAD + `soundfile` + `numpy` | `silero-vad==6.3`, `numpy`, `soundfile` | 512-sample (32 ms) 16 kHz endpointing + anti-alias linear resampling & WAV I/O ([engine/vad.py](file:///c:/Users/hp/voice-ai-platform/engine/vad.py), [engine/audio.py](file:///c:/Users/hp/voice-ai-platform/engine/audio.py)) | **Active** |
| **Local LLM** | Ollama (`qwen3:1.7b`) | Local Ollama daemon | Stateless & streaming chat (`think=false`), native `tools` JSON-Schema calls ([engine/llm.py](file:///c:/Users/hp/voice-ai-platform/engine/llm.py)) | **Active (`4b` unverified)** |
| **Embeddings & RAG** | `sentence-transformers` + `transformers` + NumPy | `sentence-transformers==6.3.0`, `transformers==5.27.0` | CPU `BAAI/bge-small-en-v1.5` (384-d `float32_le`) + WordPiece chunking + exact cosine search ([engine/embeddings.py](file:///c:/Users/hp/voice-ai-platform/engine/embeddings.py)) | **Active** |
| **Document Parsing & Schemas** | `pypdf` + `jsonschema` | `pypdf==7.3.1`, `jsonschema==4.26.0` | Safe page-by-page PDF extraction + Draft-2020-12 tool schema validation ([text_extractor.py](file:///c:/Users/hp/voice-ai-platform/backend/services/text_extractor.py), [tool_calling.py](file:///c:/Users/hp/voice-ai-platform/engine/tool_calling.py)) | **Active** |
| **Frontend Playground** | Vanilla ES6 HTML/CSS/JS + AudioWorklet | Built-in static mount (`/playground`) | Real-time WS voice UI, resampling AudioWorklet, RAG sources, Tool confirm/reject ([frontend/playground/](file:///c:/Users/hp/voice-ai-platform/frontend/playground/)) | **Active (Dev UI)** |
| **Testing, Lint & Load** | `pytest` + `ruff` + `locust` | `pytest==9.2.0`, `ruff==0.17.7`, `locust==2.48.0` | 129 isolated mocked tests, linter, Locust REST load generator ([ci.yml](file:///c:/Users/hp/voice-ai-platform/.github/workflows/ci.yml), [locustfile.py](file:///c:/Users/hp/voice-ai-platform/load_tests/locustfile.py)) | **Active (CI Drift Noted)** |

> **Important Note on Declared vs CI Dependencies:** `requirements.txt` contains the full frozen 163-package environment (`pip check` clean). However, [.github/workflows/ci.yml](file:///c:/Users/hp/voice-ai-platform/.github/workflows/ci.yml) installs only a manually listed Phase 4 subset (`fastapi`, `uvicorn`, `pydantic-settings`, `sqlalchemy`, `alembic`, `httpx`, `python-multipart`, `pytest`, `ruff`, `faster-whisper`, `kokoro`, `silero-vad`, `soundfile`, `numpy`, `scipy`, `PyJWT`, `pwdlib[argon2]`, `locust`), **omitting `kokoro-onnx`, `onnxruntime`, `sentence-transformers`, `transformers`, `cryptography`, `pypdf`, and `jsonschema`** needed by current Phase 4-Completion & Phase 5 tests.

---

## SECTION 5 — COMPLETE PROJECT FOLDER STRUCTURE

All 172 project-owned files mapped by folder with verified line counts:

```text
c:\Users\hp\voice-ai-platform\
├── .env                                (1 line; local untracked config - NOT inspected for secrets)
├── .env.example                        (160 lines; env var template - contains minor default drift vs config.py)
├── .gitignore                          (44 lines; excludes .venv, *.db, *.wav, *.onnx, *.bin, .env*, data/)
├── README.md                           (800 lines; full phase-by-phase setup, benchmarks, API docs)
├── alembic.ini                         (149 lines; Alembic config pointing to sqlalchemy.url)
├── pyproject.toml                      (10 lines; Ruff py312 rules [E, F, B] ignoring B008, E501)
├── pytest.ini                          (3 lines; testpaths=tests, norecursedirs=.venv experiments alembic)
├── requirements.txt                    (163 lines; frozen pip dependencies)
├── .github/workflows/ci.yml            (58 lines; GitHub Actions lint, Alembic roundtrip & pytest workflow)
├── alembic/                            (903 lines total across 11 files; 8 linear revisions to 834461ffc6ef)
│   ├── README (1), env.py (81), script.py.mako (28)
│   └── versions/ (ec72d260c02b -> f1abeb96c594 -> 66a32a013e1d -> cae679a99cf2 -> dac029e7956b -> d8eab9ef88af -> 68fd4aaadc0f -> 834461ffc6ef)
├── backend/                            (21,628 lines across 86 files)
│   ├── main.py                         (308 lines; FastAPI app, OpenMP env tuning, lifespan singletons, 18 routers, middleware)
│   ├── cli.py                          (114 lines; CLI bootstrap for admin user creation & legacy agent ownership)
│   ├── core/                           (1,250 lines across 9 modules: config, database, dependencies, errors, metrics, profiles, rate_limiter, security)
│   ├── models/                         (1,254 lines across 16 files: base + 15 ORM tables)
│   ├── routes/                         (4,869 lines across 19 files: 18 HTTP/WS routers + __init__.py)
│   ├── schemas/                        (2,272 lines across 18 Pydantic v2 schema modules)
│   └── services/                       (11,560 lines across 33 service modules: orchestration, RAG, ingestion, tools, SSRF, WS, locks)
├── engine/                             (2,363 lines across 10 files)
│   ├── audio.py (118)                  # SoundDevice mic/speaker helper (Phase 2/experiments)
│   ├── embeddings.py (269)             # Thread-safe BAAI/bge-small-en-v1.5 CPU provider + warmup + validation
│   ├── llm.py (411)                    # Persistent httpx Ollama client (think=false, stream, generate_with_tools)
│   ├── stt.py (384)                    # Faster Whisper STTProvider, hallucination filter, vocabulary hints, WAV decode
│   ├── text_buffer.py (129)            # Streaming SentenceBuffer with early first-clause & max-char flush
│   ├── tool_calling.py (269)           # Draft-2020-12 schema checks, canonical argument hash, Ollama native parsers
│   ├── tts.py (256)                    # Kokoro-82M PyTorch TTSProvider (fallback runtime) + WAV encoder
│   ├── tts_onnx.py (287)               # Kokoro-82M ONNX Runtime ONNXTTSProvider (default fast runtime)
│   └── vad.py (240)                    # Silero VAD provider + per-connection SileroVADSession state machine
├── experiments/                        (3,760 lines across 18 standalone CLI/benchmark scripts)
├── frontend/playground/                (2,496 lines across 4 files: index.html 281, app.js 1588, audio-worklet.js 119, styles.css 508)
├── load_tests/locustfile.py            (114 lines; Locust API load suite)
├── tests/                              (10,427 lines across 33 files: conftest.py 153 + 31 test_*.py modules = 129 test_* funcs)
└── Runtime-only ignored artifacts (not tracked in Git):
    ├── models/kokoro-onnx/             # kokoro-v1.0.onnx (325.5 MB), voices-v1.0.bin (28.2 MB)
    ├── data/knowledge_bases/           # Private owner/KB-isolated uploaded document storage
    └── voiceai.db                      # Local SQLite database (contents uninspected for privacy)
```

---

## SECTION 6 — SYSTEM ARCHITECTURE & COMPONENT INTERACTIONS

OmniPlay uses a **four-layer Modular Monolith** designed for single-process concurrency (`--workers 1`) on `127.0.0.1`:
1. **Presentation / Edge Layer:** Swagger UI (`/docs`), Developer Voice Playground (`GET /playground`), REST JSON/SSE routers (`/api/v1/*`), and `WS /ws/voice/{session_id}` guarded by security headers, request IDs, CORS/WS origin allowlists, and `InMemoryRateLimiter`.
2. **Application & Security Layer:** Dual authentication (`BearerAuth` JWT + `DeveloperAPIKey` `X-API-Key` / `Authorization: ApiKey`), strict owner-scoped queries, `VoiceTicketManager` for WebSocket handshakes, and `SessionLockManager` per-session turn exclusivity.
3. **Domain Orchestration Layer:**
   - **Stateful Turn Engine:** `conversation_service.py` (REST chat/SSE/voice) and `realtime_voice_service.py` (WebSocket streaming) coordinate `ContextManager`, `rag_service.py`, and `agent_orchestrator.py`.
   - **RAG & Ingestion:** `IngestionManager` (1-worker thread yielding to active voice inference) -> `TextExtractor` -> `TextChunker` -> `EmbeddingProvider` -> `KnowledgeCache` -> `VectorSearchService`.
   - **Tool Execution:** `ToolRegistry` (5 AST-safe/sandboxed builtins) + `CredentialService` (`MultiFernet`) + `http_tool_service.py` (pinned-IP SSRF guard) + `ToolConfirmationService` (atomic single-use DB transition).
4. **Local AI Inference Engine Layer (`engine/` & `ModelManager`):** `ModelManager` manages lazy/preloaded single-slot instances of Silero VAD, Faster Whisper (`base.en` / `small`), Ollama (`qwen3:1.7b`), Kokoro ONNX (`ONNXTTSProvider`) / PyTorch (`TTSProvider`), and `BAAI/bge-small-en-v1.5` behind `BoundedSemaphore(MAX_CONCURRENT_INFERENCE=1)` and thread-pool offloading.

```mermaid
flowchart TD
    UserBrowser["Browser Voice Playground & AudioWorklet (16kHz PCM16)"]
    RestClients["Swagger UI / Developer API Clients"]

    subgraph APIEdge["FastAPI Edge & Security (main.py)"]
        Middleware["Security Headers + RequestID + CORS + MetricsCollector"]
        RateLimit["InMemoryRateLimiter (10k LRU buckets)"]
        Auth["Auth: BearerAuth JWT / X-API-Key / VoiceTicketManager"]
    end

    subgraph Orchestration["Domain & Orchestration Services (backend/services/)"]
        SessSvc["SessionService + SessionLockManager"]
        VoicePipe["realtime_voice_service.py & conversation_service.py"]
        RAGSvc["rag_service.py + VectorSearchService + KnowledgeCache"]
        OrchSvc["agent_orchestrator.py + ToolExecutor + ToolConfirmationService"]
        IngestSvc["IngestionManager (Daemon Thread, yields to Voice)"]
        HTTPSvc["http_tool_service.py (_PinnedIPNetworkBackend SSRF Guard)"]
        CredSvc["CredentialService (MultiFernet)"]
    end

    subgraph Engine["Local AI Engine & ModelManager (BoundedSemaphore=1)"]
        VAD["Silero VADSession"]
        STT["Faster Whisper STTProvider"]
        LLM["Ollama HTTP LLMProvider (qwen3:1.7b, think=false)"]
        TTS["Kokoro ONNXTTSProvider / PyTorch Fallback"]
        Embed["BGE-small-en-v1.5 CPU EmbeddingProvider"]
    end

    SQLite[("SQLite DB (15 Tables, float32_le BLOBs)")]
    FS[("Private Storage data/knowledge_bases/")]
    ExtAPI["Allowlisted External HTTPS / Mock API"]

    UserBrowser <-->|"WS /ws/voice/{session_id} + PCM16"| Middleware
    RestClients -->|"HTTPS /api/v1/*"| Middleware
    Middleware --> RateLimit --> Auth
    Auth --> SessSvc
    SessSvc --> VoicePipe
    VoicePipe --> VAD & STT & RAGSvc & OrchSvc & TTS
    OrchSvc --> LLM & CredSvc & HTTPSvc
    HTTPSvc -->|"Pinned DNS IP"| ExtAPI
    RAGSvc --> Embed
    IngestSvc -->|"Reads"| FS
    IngestSvc --> Embed
    IngestSvc -->|"Atomic Commit"| SQLite
    SessSvc & OrchSvc & RAGSvc <-->|"Short Sync Transactions"| SQLite
```

---

## SECTION 7 — DATABASE SCHEMA, MODELS, AND MIGRATIONS

### 7.1 Database Engine & Integrity Configuration
- **Engine:** Sync SQLite (`sqlite:///./voiceai.db` default via `DATABASE_URL`), configured in [database.py](file:///c:/Users/hp/voice-ai-platform/backend/core/database.py) with `check_same_thread=False` and an engine connect event listener executing `PRAGMA foreign_keys=ON`.
- **Naming Conventions ([base.py](file:///c:/Users/hp/voice-ai-platform/backend/models/base.py)):** Consistent constraint prefixes (`ix_`, `uq_`, `ck_`, `fk_`, `pk_`) ensuring SQLite batch Alembic migrations (`render_as_batch=True` in [alembic/env.py](file:///c:/Users/hp/voice-ai-platform/alembic/env.py)) remain deterministic and reversible.
- **UUIDs & Timestamps:** Cross-DB `CHAR(32)` UUID columns and timezone-aware UTC timestamps (`utc_now`).

### 7.2 Complete 15-Table Inventory

| Table Name | Primary Key | Foreign Keys | Key Constraints & Indexes | Domain Role |
| :--- | :--- | :--- | :--- | :--- |
| `users` | `id` (`CHAR(32)`) | — | Unique `email` (`ix_users_email`), `ck_users_email_not_empty`, `ck_users_display_name_not_empty` | Authenticated account identities (`is_admin`, `is_active`, Argon2id `password_hash`) |
| `api_keys` | `id` (`CHAR(32)`) | `user_id -> users.id (CASCADE)` | Unique `key_digest` (`SHA-256`), `key_prefix`, JSON `scopes` | Developer API credentials (`omni_...` prefix, scoped & expirable) |
| `refresh_tokens` | `id` (`CHAR(32)`) | `user_id -> users.id (CASCADE)` | Unique `token_digest`, `family_id`, `replaced_by_id`, `revoked_at` | Rotating `HttpOnly` refresh cookies with family replay detection |
| `agents` | `id` (`CHAR(32)`) | `owner_id -> users.id (RESTRICT, nullable)` | 11 CheckConstraints (`temperature`, `max_tokens`, `stt_beam_size`, `retrieval_top_k`, `retrieval_min_similarity`, `rag_context_token_budget`, `knowledge_response_policy`, `max_tool_calls_per_turn`, `tool_execution_policy`) | Custom AI agent profiles, voice, prompts, RAG, and tool policies |
| `sessions` | `id` (`CHAR(32)`) | `agent_id -> agents.id (RESTRICT)` | `ck_sessions_valid_status` (`active`, `completed`, `failed`, `cancelled`), 19 `snapshot_*` columns | Stateful conversation lifecycle + immutable config snapshots |
| `messages` | `id` (`CHAR(32)`) | `session_id -> sessions.id (CASCADE)` | `ck_messages_valid_role` (`user`, `assistant`, `system`), composite index `(session_id, sequence_number, created_at)`, `sources_json` | Ordered conversation history + compact RAG provenance |
| `knowledge_bases` | `id` (`CHAR(32)`) | `owner_id -> users.id (RESTRICT)` | `ck_knowledge_bases_kb_name_not_empty`, indexes on `owner_id`, `name`, `is_active` | Owner-scoped RAG knowledge base containers |
| `agent_knowledge_bases` | `id` (`CHAR(32)`) | `agent_id -> agents.id (CASCADE)`, `knowledge_base_id -> knowledge_bases.id (CASCADE)` | Unique `uq_agent_kb_pair (agent_id, knowledge_base_id)` | Many-to-many same-owner binding between agents and KBs |
| `documents` | `id` (`CHAR(32)`) | `knowledge_base_id -> knowledge_bases.id (CASCADE)` | Unique `storage_key`, Unique `(knowledge_base_id, sha256_hash)`, `status` & `file_type` CheckConstraints, `ingestion_version` | Uploaded document metadata, SHA-256 dedup, lifecycle state, counts |
| `document_chunks` | `id` (`CHAR(32)`) | `document_id -> documents.id (CASCADE)` | Unique `(document_id, chunk_index)`, positive token/char/page checks | Normalized BGE-WordPiece-bounded text segments with page provenance |
| `document_embeddings` | `id` (`CHAR(32)`) | `chunk_id -> document_chunks.id (CASCADE)` | Unique `(chunk_id, embedding_model, model_revision)`, CHECK `length(vector_blob) = embedding_dimension * 4` | Persistent IEEE-754 `float32_le` binary vectors + normalization metadata |
| `tools` | `id` (`CHAR(32)`) | `owner_id -> users.id (RESTRICT)`, `credential_id -> tool_credentials.id (SET NULL)` | Unique `(owner_id, name)`, CHECK `tool_type IN ('builtin','http','webhook')`, `risk_classification IN ('read_only','side_effect')`, `timeout_seconds` [0.5, 30.0] | Declarative Draft-2020-12 JSON Schema tools + execution config |
| `agent_tools` | `id` (`CHAR(32)`) | `agent_id -> agents.id (CASCADE)`, `tool_id -> tools.id (CASCADE)` | Unique `(agent_id, tool_id)` | Many-to-many same-owner attachment of active tools to agents |
| `tool_credentials` | `id` (`CHAR(32)`) | `owner_id -> users.id (RESTRICT)` | Unique `(owner_id, name)`, CHECK `credential_type IN ('bearer','api_key','basic')`, `MultiFernet` ciphertext + `secret_mask` | Encrypted external API secrets (`MultiFernet`), key rotation & mask |
| `tool_executions` | `id` (`CHAR(32)`) | `owner_id -> users.id (RESTRICT)`, `agent_id -> agents.id (RESTRICT)`, `session_id -> sessions.id (SET NULL)`, `tool_id -> tools.id (SET NULL)` | CHECK `status` (11 states) & `confirmation_status` (6 states), `arguments_hash`, `idempotency_key`, `confirmation_expires_at` | Audit ledger, atomic confirmation locking, idempotency, latency |

### 7.3 Database Entity-Relationship Diagram

```mermaid
erDiagram
    users ||--o{ api_keys : "owns"
    users ||--o{ refresh_tokens : "holds"
    users ||--o{ agents : "owns"
    users ||--o{ knowledge_bases : "owns"
    users ||--o{ tools : "owns"
    users ||--o{ tool_credentials : "owns"
    users ||--o{ tool_executions : "audits"

    agents ||--o{ sessions : "runs"
    agents ||--o{ agent_knowledge_bases : "binds"
    agents ||--o{ agent_tools : "binds"
    agents ||--o{ tool_executions : "executes"

    sessions ||--o{ messages : "stores"
    sessions ||--o{ tool_executions : "triggers"

    knowledge_bases ||--o{ agent_knowledge_bases : "attached_to"
    knowledge_bases ||--o{ documents : "contains"
    documents ||--o{ document_chunks : "splits_into"
    document_chunks ||--o{ document_embeddings : "embedded_as"

    tool_credentials ||--o{ tools : "authenticates"
    tools ||--o{ agent_tools : "attached_to"
    tools ||--o{ tool_executions : "logged_in"
```

### 7.4 Complete 8-Revision Alembic Migration Chain
Current `alembic current`: **`834461ffc6ef (head)`** (linear single-head chain; reversible down to `base`):
1. `ec72d260c02b` — Initial schema for `agents`, `sessions`, `messages`.
2. `f1abeb96c594` — Add `sessions.snapshot_*` config columns and `messages.sequence_number`.
3. `66a32a013e1d` — Add `users`, `api_keys`, `refresh_tokens`, and `agents.owner_id`.
4. `cae679a99cf2` — Add `model_profile`, `tts_runtime`, `stt_beam_size`, `vocabulary_hints` to `agents` and `sessions`.
5. `dac029e7956b` — Add `knowledge_bases`, `documents`, `agent_knowledge_bases`.
6. `d8eab9ef88af` — Add `document_chunks`, `document_embeddings`, and `documents.embedded_chunk_count` / `ingestion_version`.
7. `68fd4aaadc0f` — Add agent & session RAG config columns (`rag_enabled`, `retrieval_*`, `knowledge_response_policy`) and `messages.sources_json`.
8. `834461ffc6ef` — Add `tool_credentials`, `tools`, `agent_tools`, `tool_executions`, and agent/session `tools_enabled` / `max_tool_calls_per_turn` / `tool_execution_policy`.

---

## SECTION 8 — COMPLETE API SURFACE (REST + WEBSOCKET + SSE)

FastAPI exposes **74 total routes** (**73 HTTP routes** + **1 WebSocket endpoint**) spanning **53 unique OpenAPI paths**, with dual Swagger UI security schemes (`BearerAuth` JWT + `DeveloperAPIKey` via `X-API-Key`; `Authorization: ApiKey` also accepted; `Authorization` takes precedence).

### 8.1 Authentication, API Keys, Health, Metrics & Model Catalogue

| Method | Path | Auth / Required Scope | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Public | Service identity (`name`, `version`, `status`, `/docs` link) |
| `GET` | `/playground` | Public (HTML) | Serves browser voice playground UI ([index.html](file:///c:/Users/hp/voice-ai-platform/frontend/playground/index.html)) |
| `GET` | `/api/v1/health` | Public | Fast liveness check (`models_verified: false`) |
| `GET` | `/api/v1/health/ready` | Public | SQLite readiness (`SELECT 1` -> `200`/`503`) |
| `GET` | `/api/v1/health/models` | Authenticated (JWT or Key) | Live Ollama probe + VAD/STT/TTS/Embedding loaded & warm states |
| `GET` | `/api/v1/metrics` | Authenticated (JWT or Key) | Bounded latency stats, status counts, WS & inference concurrency |
| `GET` | `/api/v1/models` | Authenticated (JWT or Key) | Configured models + `fast` / `balanced` / `high_accuracy` profile specs |
| `POST` | `/api/v1/models/warmup` | `inference:execute` | Warm up VAD, STT, TTS, LLM (`?include_embeddings=true` optional) |
| `POST` | `/api/v1/models/embeddings/warmup` | `knowledge:write` | Warm up `BAAI/bge-small-en-v1.5` embedding engine |
| `POST` | `/api/v1/auth/register` | Public (Gated `PUBLIC_REGISTRATION_ENABLED`) | Register account (`403` by default) |
| `POST` | `/api/v1/auth/login` | Public (Rate limited `10/min`) | Issue JWT access token + `HttpOnly` refresh cookie + JSON refresh token |
| `POST` | `/api/v1/auth/refresh` | Public (Body or Cookie) | Rotate refresh token family; revoke family on replay |
| `POST` | `/api/v1/auth/logout` | Public (Body or Cookie) | Revoke refresh family & clear cookie |
| `GET` | `/api/v1/auth/me` | JWT Only (`BearerAuth`) | Current user profile |
| `POST`, `GET` | `/api/v1/api-keys` | JWT Only (`BearerAuth`) | Create (returns `omni_...` plaintext once) / list user API keys |
| `GET`, `DELETE` | `/api/v1/api-keys/{key_id}` | JWT Only (`BearerAuth`) | Inspect / revoke API key |

### 8.2 Agents, Inference, Sessions & Real-Time WebSocket

| Method | Path | Auth / Required Scope | Purpose |
| :--- | :--- | :--- | :--- |
| `POST`, `GET` | `/api/v1/agents` | `agents:write` / `agents:read` | Create agent (with profile/RAG/tools defaults) / paginated owner list |
| `GET`, `PATCH`, `DELETE` | `/api/v1/agents/{agent_id}` | `agents:read` / `agents:write` | Retrieve, partial update, or soft-deactivate (`is_active=false`) |
| `POST` | `/api/v1/stt` | `inference:execute` | Upload WAV (`<= 10 MB`, `<= 30s`) -> Whisper transcript + stage timings |
| `POST` | `/api/v1/tts` | `inference:execute` | Synthesize text -> 24 kHz `audio/wav` (`X-Inference-Latency` headers) |
| `POST` | `/api/v1/chat` | `inference:execute` | Stateless agent turn (supports RAG + Tool Calling) |
| `POST` | `/api/v1/chat/stream` | `inference:execute` | Stateless SSE token/tool/RAG event stream (`text/event-stream`) |
| `POST` | `/api/v1/voice` | `inference:execute` | Stateless WAV -> STT -> (RAG+Tools+LLM) -> TTS WAV (`X-RAG-*`, `X-Tool-*` headers) |
| `POST`, `GET` | `/api/v1/sessions` | `sessions:write` / `sessions:read` | Create immutable-snapshot session / list owner sessions |
| `GET` | `/api/v1/sessions/{session_id}` | `sessions:read` | Retrieve session metadata + immutable snapshot settings |
| `GET` | `/api/v1/sessions/{session_id}/messages` | `sessions:read` | Deterministic ordered messages (`sequence_number ASC, created_at ASC`) |
| `POST` | `/api/v1/sessions/{session_id}/end` | `sessions:write` | Transition active session to `completed` / `cancelled` / `failed` |
| `POST` | `/api/v1/sessions/{session_id}/token` | `sessions:write` + `inference:execute` | Mint single-use 60s WS ticket bound to `(user_id, session_id, agent_id)` |
| `POST` | `/api/v1/sessions/{session_id}/chat` | `sessions:write` + `inference:execute` | Stateful multi-turn chat + persistent history + RAG + Tools |
| `POST` | `/api/v1/sessions/{session_id}/chat/stream` | `sessions:write` + `inference:execute` | Stateful SSE streaming turn |
| `POST` | `/api/v1/sessions/{session_id}/voice` | `sessions:write` + `inference:execute` | Stateful WAV -> WAV voice turn persisting transcript & reply |
| **`WS`** | **`/ws/voice/{session_id}`** | Single-use WS auth ticket (`<= 5s`) | Bidirectional real-time half-duplex streaming voice protocol |

### 8.3 Knowledge Bases, Documents, Search, Tools, Credentials & Confirmations

| Resource Group | Method & Path | Required Scopes | Purpose |
| :--- | :--- | :--- | :--- |
| **Knowledge Bases** | `POST/GET /api/v1/knowledge-bases`, `GET/PATCH/DELETE /api/v1/knowledge-bases/{knowledge_base_id}` | `knowledge:write` / `knowledge:read` | Owner-scoped KB CRUD; `DELETE` performs soft deactivation |
| **Agent-KB Links** | `POST/GET/DELETE /api/v1/agents/{agent_id}/knowledge-bases` (+ `/{knowledge_base_id}`) | `agents:write\|read` + `knowledge:read` | Same-owner active KB attachment/detachment & listing |
| **Documents** | `POST/GET /api/v1/knowledge-bases/{knowledge_base_id}/documents`, `GET/DELETE /api/v1/documents/{document_id}`, `GET /status`, `POST /process`, `GET /chunks` | `knowledge:write` / `knowledge:read` | Streaming SHA-256 upload, status telemetry, manual retry/reprocess, chunk listing, cascade delete |
| **Semantic Search** | `POST /api/v1/knowledge-bases/{knowledge_base_id}/search`, `POST /api/v1/agents/{agent_id}/knowledge/search` | `knowledge:read` (+ `agents:read`) | Exact NumPy cosine + lexical hybrid retrieval across authorized ready chunks |
| **Tools & Builtins** | `GET /api/v1/tools/builtins`, `POST/GET /api/v1/tools`, `GET/PATCH/DELETE /api/v1/tools/{tool_id}`, `POST/GET/DELETE /api/v1/agents/{agent_id}/tools` (+ `/{tool_id}`) | `tools:read\|write` (+ `agents:read\|write`) | Approved builtin catalogue, JSON Schema tool CRUD, smart hard/soft delete, agent binding |
| **Credentials** | `POST/GET /api/v1/credentials`, `GET/PATCH/DELETE /api/v1/credentials/{credential_id}` | **JWT Only (`BearerAuth`)** | `MultiFernet` encrypted secret storage (`403` for API keys, `503` fail-closed if master key missing) |
| **Tool Executions** | `GET /api/v1/tool-executions`, `GET /api/v1/sessions/{session_id}/tool-executions`, `GET /api/v1/tool-executions/{execution_id}`, `POST /confirm`, `POST /reject` | `tools:read` / `tools:execute` (+ `sessions:read`) | Execution audit logs + atomic single-use confirmation/rejection with argument hash verification |

### 8.4 Authentication & WebSocket Ticket Sequence Diagram

```mermaid
sequenceDiagram
    participant Client as Browser / Client
    participant API as FastAPI Auth & Sessions
    participant TicketMgr as VoiceTicketManager (Memory)
    participant WS as WS /ws/voice/{session_id}

    Client->>API: POST /api/v1/auth/login (email, password)
    API-->>Client: 200 OK (JWT access_token + HttpOnly refresh_token cookie)
    Client->>API: POST /api/v1/sessions/{session_id}/token (Bearer access_token)
    API->>TicketMgr: mint(user_id, session_id, agent_id, ttl=60s)
    API-->>Client: 200 OK (single-use ticket)
    Client->>WS: WebSocket Connect (Origin check + Rate limit + Concurrent <= 4)
    Client->>WS: {"type": "auth", "ticket": "..."} (must arrive <= 5.0s)
    WS->>TicketMgr: consume_ticket() (atomic single-use check)
    WS-->>Client: {"type": "ready", "input_audio_format": "16kHz pcm_s16le", "rag": ..., "tools": ...}
```

---

## SECTION 9 — REAL-TIME VOICE AI PIPELINE (END-TO-END TRACE)

Executed inside [websocket.py](file:///c:/Users/hp/voice-ai-platform/backend/routes/websocket.py) and [realtime_voice_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/realtime_voice_service.py):

1. **Client Capture & Resampling:** Browser `AudioWorklet` ([audio-worklet.js](file:///c:/Users/hp/voice-ai-platform/frontend/playground/audio-worklet.js)) captures native mic audio (e.g., `48 kHz`), performs anti-alias linear resampling to `16,000 Hz`, packs `pcm_s16le` binary frames (1024+ samples), and transmits over WS only while half-duplex state is `listening`/`recording`.
2. **VAD Framing & Endpointing:** [StreamingAudioBuffer](file:///c:/Users/hp/voice-ai-platform/backend/services/audio_buffer.py) aligns chunks into `512`-sample (`32 ms`) frames with a `10`-frame (`320 ms`) pre-buffer and `30s` ceiling. `SileroVADSession` ([vad.py](file:///c:/Users/hp/voice-ai-platform/engine/vad.py)) runs off the event loop (`threshold=0.5`, `min_speech_ms=128`, `silence_ms=500`). False speech triggers `cancel` -> `listening`; real speech endpoints emit `speech_ended`.
3. **Half-Duplex Lock & Turn Start:** Receiving `speech_ended` sets `accepting_audio=False` and launches `_run_turn_bg` with a unique `turn_id` and `threading.Event` cancel flag.
4. **Off-Loop Turn Execution (`execute_realtime_voice_turn`):**
   - Loads immutable `AgentSnapshot` and chronological SQLite history, then immediately closes read DB transaction (`db.rollback()`, `db.close()`).
   - Acquires `SessionLockManager` per-session exclusive lock and `ModelManager.inference_semaphore` (`MAX_CONCURRENT_INFERENCE=1`).
   - **STT:** [STTProvider](file:///c:/Users/hp/voice-ai-platform/engine/stt.py) checks RMS energy / hallucination heuristics (`is_hallucinated_transcript`), transcribes using session's `stt_model` / `stt_beam_size` / `vocabulary_hints` (`hotwords`), and pushes `transcript` over WS (`_put_backpressured`).
   - **RAG & Tool Decision:** If `tools_enabled=False`, calls `prepare_rag_turn_sync` (emits `retrieval_started`, `retrieval_completed`, `knowledge_sources`). If `tools_enabled=True`, delegates to `agent_orchestrator.py` (max 2 tool rounds, max 3 calls/turn; confirmation gates emit `tool_confirmation_required` and pause side-effects safely without waiting).
   - **LLM + Concurrent Sentence-Level TTS Streaming:** Streams tokens into [SentenceBuffer](file:///c:/Users/hp/voice-ai-platform/engine/text_buffer.py) (`min_chars=6`, `max_chars=110`, `first_chunk_max_chars=60` in realtime voice). Eligible clauses flush immediately into a bounded `queue.Queue` consumed concurrently by a TTS worker thread running `ONNXTTSProvider` (or PyTorch fallback), streaming `24,000 Hz pcm_s16le` binary frames into an outgoing bounded queue (`WS_OUTGOING_AUDIO_QUEUE_SIZE=32`).
5. **Persistence & Turn Completion:** Persists `user` + `assistant` messages atomically in SQLite with `sequence_number` and `sources_json`, emits `audio_end` and `turn_completed` (with full non-negative `turn_id`-scoped telemetry breakdown), and waits for client `playback_done` (or `60s` timeout) before resetting buffers and emitting `listening`.

### 9.1 Real-Time Streaming Voice Architecture & Timing Sequence

```mermaid
flowchart LR
    Mic["Mic Capture 48kHz"] --> Worklet["AudioWorklet Resample 16kHz PCM16"]
    Worklet -->|"Binary WS"| Buf["StreamingAudioBuffer (512-sample frames + 320ms pre-buffer)"]
    Buf --> VAD["Silero VAD (threshold=0.5, silence=500ms)"]
    VAD -->|"speech_ended"| STT["Faster Whisper (base.en/small, int8/cuda auto)"]
    STT --> Guard{"Hallucination / Empty Guard"}
    Guard -->|"Filtered"| Listen["Resume listening"]
    Guard -->|"Valid text"| RAG["Authorized RAG Pre-filter + KnowledgeCache (32MB LRU)"]
    RAG --> Orch{"tools_enabled?"}
    Orch -->|"No"| LLM["Ollama qwen3:1.7b stream=true"]
    Orch -->|"Yes"| ToolLoop["AgentOrchestrator (<=2 rounds, <=3 calls, confirm gate)"] --> LLM
    LLM -->|"Tokens"| SB["SentenceBuffer (min=6, first_max=60, max=110)"]
    SB -->|"Clauses"| TTS["Kokoro ONNX / PyTorch Worker (24kHz PCM16)"]
    TTS --> OutQ["Bounded Audio Queue (depth=32)"] --> WSOut["WS Writer -> Web Audio API Playback"]
```

```mermaid
sequenceDiagram
    participant Browser as Browser Playground
    participant WS as WS Route & Voice Service
    participant Whisper as Faster Whisper
    participant RAGTool as RAG & AgentOrchestrator
    participant Ollama as Ollama Qwen3 1.7B
    participant Kokoro as Kokoro ONNX + SentenceBuffer

    Note over Browser,WS: Half-duplex listening state
    Browser->>WS: Binary PCM16 frames (16kHz, 32ms chunks)
    WS-->>Browser: {"type": "speech_started", "turn_id": "T1"}
    Note over Browser,WS: >=500ms silence detected by Silero VAD
    WS-->>Browser: {"type": "speech_ended", "turn_id": "T1", "endpoint_detection_delay_ms": 500}
    WS->>Whisper: transcribe(utterance, hotwords=vocabulary_hints)
    Whisper-->>WS: transcript text
    WS-->>Browser: {"type": "transcript", "text": "..."}
    WS->>RAGTool: prepare_rag +/or native tool rounds
    RAGTool-->>Browser: {"type": "retrieval_completed"} / {"type": "tool_*"}
    WS-->>Browser: {"type": "thinking"}
    par Concurrent LLM & TTS Streaming
        WS->>Ollama: POST /api/chat (stream=true, think=false)
        Ollama-->>WS: assistant_text_delta tokens
        WS-->>Browser: {"type": "assistant_text_delta"}
        WS->>Kokoro: SentenceBuffer clauses -> TTS queue
        Kokoro-->>WS: 24kHz PCM16 audio chunks
        WS-->>Browser: {"type": "audio_start"} + Binary PCM16 frames
    end
    WS-->>Browser: {"type": "audio_end"} + {"type": "turn_completed", "metrics": ...}
    Browser-->>WS: {"type": "playback_done", "turn_id": "T1"}
    WS-->>Browser: {"type": "listening"}
```

---

## SECTION 10 — KNOWLEDGE BASE, DOCUMENT INGESTION & LOCAL EMBEDDINGS

Implemented in Phases 5.1–5.3 ([knowledge_base_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/knowledge_base_service.py), [document_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/document_service.py), [storage_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/storage_service.py), [ingestion_manager.py](file:///c:/Users/hp/voice-ai-platform/backend/services/ingestion_manager.py), [document_processor.py](file:///c:/Users/hp/voice-ai-platform/backend/services/document_processor.py), [text_extractor.py](file:///c:/Users/hp/voice-ai-platform/backend/services/text_extractor.py), [text_chunker.py](file:///c:/Users/hp/voice-ai-platform/backend/services/text_chunker.py), [engine/embeddings.py](file:///c:/Users/hp/voice-ai-platform/engine/embeddings.py)).

- **Secure Storage & Quotas:** Multipart uploads (`.pdf`, `.txt`, `.md`) read incrementally with streaming SHA-256 hashing; enforces `10 MB` file limit, `50 MB` KB quota, and `100 MB` user quota; rejects KB SHA-256 duplicates (`409`); writes atomically outside web roots to `data/knowledge_bases/<owner_uuid>/<kb_uuid>/<storage_key>.<ext>` with traversal & symlink resolution checks. Private paths are never returned by APIs.
- **Bounded Background Ingestion (`IngestionManager`):** Single-worker daemon thread (`KNOWLEDGE_QUEUE_MAX_SIZE=32`, `KNOWLEDGE_MAX_CONCURRENT_JOBS=1`). On FastAPI startup, `recover_interrupted_jobs()` resets any mid-flight `queued`/`processing`/`embedding` documents from a prior crash to `failed`. Yields between embedding batches (`batch_size=16`) when active voice inference is holding `ModelManager`.
- **Extraction & Token-Aware Chunking:** `pypdf==7.3.1` page-by-page extraction (`max_pages=100`, `max_chars=500,000`) rejects encrypted/corrupted files and detects scanned image-only PDFs (`OCR is not yet supported`). `TextChunker` tokenizes using HuggingFace BGE WordPiece tokenizer (`target=256`, `overlap=32`, `max=450` tokens, ceiling `512` tokens, max `1000` chunks/doc), preserving `page_start`/`page_end` and `section_heading`.
- **Local Vector Storage (`BAAI/bge-small-en-v1.5`):** Runs strictly on CPU (`EMBEDDING_DEVICE=cpu`, 4 PyTorch threads, `trust_remote_code=False`, MIT license), emitting L2 unit-normalized **384-dimensional** vectors stored as little-endian IEEE-754 `float32_le` (`1536`-byte BLOBs) in `document_embeddings`. Committed atomically via `ingestion_version` before marking `Document.status = 'ready'`.

```mermaid
flowchart TD
    Upload["POST /knowledge-bases/{id}/documents (.pdf, .txt, .md <= 10MB)"]
    Stream["Incremental Read + SHA-256 + Quota & Dedup Checks"]
    Disk["Atomic Save -> data/knowledge_bases/{owner}/{kb}/{uuid}.{ext}"]
    Queue["IngestionManager Queue (max=32, workers=1)"]
    Recover["Startup Recovery: interrupted queued/processing/embedding -> failed"]
    Extract["TextExtractor (pypdf <=100 pages OR UTF-8 TXT/MD, <=500k chars)"]
    Chunk["TextChunker (BGE WordPiece: target=256, overlap=32, max=450 tokens)"]
    Embed["EmbeddingProvider BAAI/bge-small-en-v1.5 (CPU, batch=16, 384-d float32_le, yields to Voice)"]
    Commit["Short Atomic SQLite Tx: document_chunks + document_embeddings -> status='ready' + Cache Invalidate"]

    Upload --> Stream --> Disk --> Queue --> Extract --> Chunk --> Embed --> Commit
    Recover -.-> Queue
```

---

## SECTION 11 — SEMANTIC RETRIEVAL & REAL-TIME RAG ARCHITECTURE

Implemented in Phases 5.4–5.5 ([vector_search_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/vector_search_service.py), [retrieval_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/retrieval_service.py), [knowledge_cache.py](file:///c:/Users/hp/voice-ai-platform/backend/services/knowledge_cache.py), [retrieval_policy.py](file:///c:/Users/hp/voice-ai-platform/backend/services/retrieval_policy.py), [rag_context_builder.py](file:///c:/Users/hp/voice-ai-platform/backend/services/rag_context_builder.py), [rag_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/rag_service.py)).

- **Authorized Candidate Pre-Filtering:** SQL queries strictly constrain `owner_id`, `knowledge_bases.is_active == True`, `documents.status == 'ready'`, and `agent_knowledge_bases` attachment before any similarity computation. Cross-tenant KB IDs fail at the DB boundary (`404`). Model/revision mismatches against stored vectors raise `409 Conflict`.
- **Hybrid Exact NumPy Search & Bounded Cache:** Uses `EmbeddingProvider` with the BGE query instruction prefix (`"Represent this sentence for searching relevant passages: "`). `KnowledgeCache` maintains a 32 MB LRU byte-capped KB matrix cache and 128-entry query cache keyed by snapshot signature, invalidated immediately on upload, delete, KB deactivation, or agent detach. Corpora >32 MB cache limit up to `25,000` chunks fall back to batched `2,000`-row scans. Similarity uses normalized dot product plus a bounded lexical exact-term boost (`test_phase58_hardening.py`) while enforcing `min_similarity` (`0.45` default in `config.py`).
- **Retrieval Policy & Prompt-Injection Boundaries:** `RetrievalPolicy` skips retrieval on pure phatic greetings without extra LLM calls and expands short follow-ups with the prior user turn. `rag_context_builder.py` separates:
  1. Trusted system persona + `apply_assistant_identity_boundary` + `[GROUNDING & SAFETY RULES]` (`knowledge_only` vs `hybrid` policy).
  2. Delimited `[UNTRUSTED_KNOWLEDGE_EVIDENCE]...[/UNTRUSTED_KNOWLEDGE_EVIDENCE]` block capped to `rag_context_token_budget` (`700` Qwen tokens via `ceil(chars/3.2) + 8`).
  3. Chronological bounded history turns.
  4. Current user prompt (included once).

```mermaid
flowchart LR
    Query["User Query (<=1000 chars)"] --> Pol{"RetrievalPolicy (Phatic Skip / Follow-up Expand)"}
    Pol -->|"Skip"| DirectLLM["Direct LLM Turn"]
    Pol -->|"Retrieve"| AuthSQL["SQLite Authorized Candidate Pre-Filter (owner, active KB, ready doc)"]
    AuthSQL --> QEmbed["BGE Query Embedding (CPU off-loop + 128-entry Query Cache)"]
    QEmbed --> Cache{"KnowledgeCache Hit (<=32MB LRU)?"}
    Cache -->|"Hit"| Matrix["Cached Float32 Matrix"]
    Cache -->|"Miss / Oversized"| Scan["Load / Batched SQL Scan (<=25k chunks, 2k/batch)"]
    Matrix & Scan --> Dot["NumPy Cosine Dot Product + Hybrid Lexical Boost (>=threshold)"]
    Dot --> Budget["Select Top-K & Deduplicate within Qwen Token Budget (700)"]
    Budget --> Guard["Wrap in [UNTRUSTED_KNOWLEDGE_EVIDENCE] Boundary -> Qwen3 LLM"]
```

---

## SECTION 12 — TOOL CALLING, CREDENTIALS, HTTP/WEBHOOK & CONFIRMATION

Implemented in Phases 5.6–5.8 ([engine/tool_calling.py](file:///c:/Users/hp/voice-ai-platform/engine/tool_calling.py), [tool_registry.py](file:///c:/Users/hp/voice-ai-platform/backend/services/tool_registry.py), [tool_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/tool_service.py), [tool_executor.py](file:///c:/Users/hp/voice-ai-platform/backend/services/tool_executor.py), [tool_confirmation_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/tool_confirmation_service.py), [credential_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/credential_service.py), [http_tool_service.py](file:///c:/Users/hp/voice-ai-platform/backend/services/http_tool_service.py), [agent_orchestrator.py](file:///c:/Users/hp/voice-ai-platform/backend/services/agent_orchestrator.py)).

- **Native Structured Tool Calling:** Uses Ollama `/api/chat` native `tools` definitions (`stream=false` during decision rounds, `think=false`). Draft-2020-12 JSON Schemas enforce `type="object"`, depth <= 6, size <= 16 KB, and block `$ref`/`$dynamicRef`. No `eval`, `exec`, shell execution, or DB-stored Python code (`422` rejected). Includes schema-guided numeric coercion and unit alias normalization.
- **5 Approved Built-In Handlers:** `get_current_datetime` (IANA `zoneinfo`), `calculate` (AST-walked arithmetic max 32 nodes), `convert_units` (length/mass/temp), `search_knowledge_base` (agent-scoped KB search), and `demo_check_appointment_slots` (`synthetic_demo=true`).
- **Encrypted Credentials:** `MultiFernet` using `CREDENTIAL_ENCRYPTION_KEY` (must be distinct from `JWT_SECRET_KEY`; **fails closed with `HTTP 503`** if empty/invalid). API key authentication is rejected (`403`) on `/api/v1/credentials*`; only JWT holders can manage secrets. Secret-like JSON keys are stripped recursively before LLM feedback or DB logging.
- **SSRF-Hardened HTTP & Webhooks:** Default-deny external host/port allowlists (`HTTP_TOOLS_REQUIRE_HTTPS=true`, `HTTP_TOOLS_ALLOWED_PORTS=[443]`, `HTTP_TOOLS_ALLOW_REDIRECTS=false`), blocks private/loopback/link-local/`169.254.169.254` IPs unless host matches explicit `HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS`, validates path placeholders against traversal, pins DNS IP onto `_PinnedIPNetworkBackend` (`httpcore.SyncBackend`), disables env proxy bypass (`trust_env=false`), caps responses at `262,144` bytes, signs webhooks with `X-OmniPlay-Timestamp` + `X-OmniPlay-Signature-256` (HMAC-SHA256) + `Idempotency-Key`, and marks ambiguous side-effect timeouts as `unknown_outcome`.
- **Single-Use Atomic Confirmation Gate:** Tools marked `side_effect` / `requires_confirmation=true` (or agent `tool_execution_policy='confirm_all'`) pause in `status='awaiting_confirmation'` with `confirmation_expires_at` (`300s`) and canonical SHA-256 `arguments_hash`. `POST /tool-executions/{id}/confirm` performs an atomic conditional DB `UPDATE ... WHERE status='awaiting_confirmation'`, re-verifies `expected_arguments_hash`, ownership, agent link, and expiry, and rejects replays/races with `409 Conflict`.

```mermaid
stateDiagram-v2
    [*] --> requested: LLM emits tool_call
    requested --> validating: Parse & JSON Schema check
    validating --> failed: Schema / arg / auth error
    validating --> awaiting_confirmation: side_effect or confirm_all policy
    validating --> executing: read_only & auto-approved
    awaiting_confirmation --> approved: Atomic POST /confirm (hash + TTL + perm ok)
    awaiting_confirmation --> rejected: POST /reject
    awaiting_confirmation --> expired: TTL > 300s elapsed
    awaiting_confirmation --> cancelled: Session ended / cancelled
    approved --> executing: Re-verify owner/tool/agent active
    executing --> succeeded: Verified response + sanitized output
    executing --> failed: Sanitized 4xx / SSRF / builtin error
    executing --> unknown_outcome: Ambiguous side-effect timeout/disconnect
```

---

## SECTION 13 — AI MODEL INVENTORY, PROFILES & HARDWARE FIT

### 13.1 Model & Runtime Matrix
| Component | Default Model / Runtime | Execution Device & Threading | Verified Local Assets / Memory | Config Profile Notes |
| :--- | :--- | :--- | :--- | :--- |
| **STT** | `base.en` (`faster-whisper==1.2.1` / `ctranslate2==4.9.2`) | `STT_DEVICE="auto"` (`int8_float16` CUDA or `int8` CPU, `threads=4`, `workers=1`) | Cached HF (`base.en` / `small`) | Default `base.en` (`beam=1`) is English-only; `small` (`beam=3`) enables multilingual STT |
| **VAD** | `silero-vad==6.3` | CPU (`PYTORCH_CPU_THREADS=8`, `interop=1`, `inference_mode`) | Bundled wheel asset | `512`-sample frames (`32 ms`), `threshold=0.5`, `silence_ms=500`, `min_speech_ms=128` |
| **LLM** | `qwen3:1.7b` (via Ollama HTTP `127.0.0.1:11434`) | GPU RTX 3050 (~`1.4 GB` VRAM loaded) | `8f68893c685c` verified in Ollama | `think=false`, `num_ctx=2048`, `keep_alive="15m"`; `qwen3:4b` supported in schema only (unbenchmarked) |
| **TTS (Primary)** | `hexgrad/Kokoro-82M` via `kokoro-onnx==0.6.1` | `CPUExecutionProvider`, `intra_op=4`, `inter_op=1` | `models/kokoro-onnx/kokoro-v1.0.onnx` (325.5 MB), `voices-v1.0.bin` (28.2 MB) | Sentence-splitting + `SentenceBuffer` cuts ~`427 MB` RSS (vs `1074 MB` PyTorch) |
| **TTS (Fallback)** | `hexgrad/Kokoro-82M` via `kokoro==0.9.4` (PyTorch) | CPU (`PYTORCH_CPU_THREADS=8`) | PyTorch HF cache | Selected via `model_profile="balanced"` or `TTS_RUNTIME="pytorch"` |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (`sentence-transformers==6.3.0`) | CPU (`EMBEDDING_DEVICE="cpu"`, `threads=4`, `batch=16`) | ~`133 MB` safetensors (`384`-d normalized) | English-only semantic & hybrid lexical search; offline lock via `EMBEDDING_LOCAL_FILES_ONLY=true` |

### 13.2 Configured Profiles (`backend/core/profiles.py`)
- **`fast` (Default for new English agents):** `base.en` (`beam=1`) + `qwen3:1.7b` + `kokoro-onnx` (`en` required; non-English rejected `422`).
- **`balanced`:** `base.en` (`beam=1`) + `qwen3:1.7b` + `kokoro` PyTorch fallback (`en` required).
- **`high_accuracy`:** `small` (`beam=3`) + `qwen3:1.7b` + `kokoro-onnx` (multilingual STT: `en`, `es`, `fr`, `de`, `it`, `pt`, `hi`, `ja`, `ko`, `zh`; explicitly documents `tts_hindi_supported=False`).

---

## SECTION 14 — FRONTEND / BROWSER VOICE PLAYGROUND ARCHITECTURE

Located in [frontend/playground/](file:///c:/Users/hp/voice-ai-platform/frontend/playground/) (**2,496 lines** across 4 static files, served at `GET /playground` via FastAPI `StaticFiles` / HTML route; **no React/npm build step**):
- **`index.html` (281 lines) & `styles.css` (508 lines):** Single-page developer console featuring Auth panel, Agent/Profile/Language/Vocabulary/RAG-Policy/Tool-Policy controls, Session lifecycle controls, Mic visualizer canvas, Model readiness cards, Knowledge Grounding & Sources viewer, Attached Tools + Confirmation modal/cards + Execution log, and detailed per-turn §38 latency telemetry grid.
- **`audio-worklet.js` (119 lines):** `AudioWorkletProcessor` performing live sample-rate conversion from browser mic rate (typically `48 kHz`) down to `16 kHz` PCM16 (`Int16Array`), emitting RMS levels and respecting `set_muted` half-duplex gating.
- **`app.js` (1,588 lines):**
  - Stores JWT `access_token` strictly in closure memory (never `localStorage`) and silently refreshes via `HttpOnly` cookie on `/api/v1/auth/refresh`.
  - Mints single-use WS ticket (`POST /api/v1/sessions/{id}/token`) and transmits `{"type": "auth", "ticket": "..."}` as first frame.
  - Schedules incoming `24 kHz` binary PCM16 chunks continuously onto Web Audio `AudioBufferSourceNode` timeline and acknowledges completion via `{"type": "playback_done", "turn_id": ...}`.
  - Uses independent `performance.now()` browser monotonic timestamps cleanly without subtracting server wall clocks.

```mermaid
flowchart LR
    UI["index.html + styles.css (Developer Console)"]
    JS["app.js (1,588 LOC): In-Memory JWT, Session/Agent CRUD, Metrics Grid, Confirmation UI"]
    Worklet["audio-worklet.js (119 LOC): 48kHz->16kHz PCM16 Resampler & Half-Duplex Mute"]
    WebAudio["Web Audio API 24kHz Scheduled AudioBufferSourceNode"]
    Backend["FastAPI /api/v1/* + WS /ws/voice/{session_id}"]

    UI <--> JS
    JS <-->|"REST JSON + Ticket Mint"| Backend
    Worklet -->|"Binary PCM16 16kHz"| JS -->|"WS Binary"| Backend
    Backend -->|"WS Binary 24kHz + Events"| JS --> WebAudio
    WebAudio -->|"onended -> playback_done(turn_id)"| JS
```

---

## SECTION 15 — SECURITY, AUTHENTICATION, AUTHORIZATION & HARDENING

1. **Password & Token Security ([security.py](file:///c:/Users/hp/voice-ai-platform/backend/core/security.py)):** Argon2id via `pwdlib`, HS256 JWT (`15 min` default access expiry, strict `iss`/`aud`/`exp`/`type="access"` checks), rotated `7 day` `HttpOnly` refresh cookies stored as SHA-256 digests with full `family_id` revocation upon token reuse replay, and fail-fast startup rejection (`AuthConfigurationError`) if `JWT_SECRET_KEY` is missing, `<32` chars, or placeholder text.
2. **Scoped API Keys (`10` Supported Scopes):** `omni_`-prefixed keys stored only as SHA-256 digests (`key_prefix` displayed); supports `agents:read`, `agents:write`, `sessions:read`, `sessions:write`, `inference:execute`, `knowledge:read`, `knowledge:write`, `tools:read`, `tools:write`, `tools:execute`. Existing keys never gain newly added scopes automatically. API keys are denied (`403`) on `/auth/me`, `/api-keys*`, and `/credentials*`.
3. **Tenant & Resource Isolation:** Every DB service filters strictly by `owner_id == principal.user_id`. Cross-user access returns `404` (preventing UUID existence enumeration), and legacy unowned agents (`owner_id IS NULL`) require explicit CLI assignment (`python -m backend.cli assign-legacy-agents`).
4. **Edge Rate Limiting & Hardening ([rate_limiter.py](file:///c:/Users/hp/voice-ai-platform/backend/core/rate_limiter.py), [errors.py](file:///c:/Users/hp/voice-ai-platform/backend/core/errors.py)):** 10,000-bucket LRU sliding windows (`10/min` login, `5/min` register, `120/min` REST, `30/min` inference, `20/min` WS handshake, `80/s` WS audio frames, max `4` concurrent WS connections). Spoofed `X-Forwarded-For` headers are ignored unless `TRUST_PROXY_HEADERS=true`. Every HTTP response includes `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and strict `CORS_ALLOWED_ORIGINS`.
5. **Credential Encryption, SSRF & Confirmation:** `MultiFernet` fail-closed at `503` if `CREDENTIAL_ENCRYPTION_KEY` is empty or matches `JWT_SECRET_KEY`; `_PinnedIPNetworkBackend` defeats DNS rebinding & blocks private/metadata IPs; single-use DB `UPDATE` prevents confirmation replay/TOCTOU races.
6. **Prompt Injection Boundary Caveat:** `[UNTRUSTED_KNOWLEDGE_EVIDENCE]` and `[UNTRUSTED_TOOL_OUTPUT]` delimiters + system rules successfully prevented unauthorized tool calls (`0` unconfirmed bookings in Phase 5.8 QA), **but compact 1.7B models do not provide mathematical prompt-injection immunity** and can repeat adversarial text verbally if directly prompted.

---

## SECTION 16 — CONFIGURATION, DRIFT AUDIT & ENVIRONMENT REFERENCE

Centralized configuration lives in [backend/core/config.py](file:///c:/Users/hp/voice-ai-platform/backend/core/config.py) (`Settings` loaded from `.env`, `utf-8`, `extra="ignore"`).

### 16.1 Critical Configuration & Documentation Drift Findings
Inspection of `.env.example` (160 lines), `.github/workflows/ci.yml` (58 lines), and [config.py](file:///c:/Users/hp/voice-ai-platform/backend/core/config.py) revealed concrete drift:

| Setting / Item | Verified `config.py` Runtime Default | `.env.example` / `README.md` / `ci.yml` Value | Drift Risk |
| :--- | :--- | :--- | :--- |
| `STT_DEVICE` | `"auto"` (CUDA `int8_float16` -> CPU `int8` fallback) | `.env.example` still sets `"cpu"` | Copying `.env.example` overrides auto-GPU optimization (`0.23s` vs `0.64–1.65s`) |
| `TTS_ONNX_INTRA_OP_THREADS` | `4` | `.env.example` & `README` profile table list `8` | Contention tuning (`4` threads won Phase 5.8 sweep) overridden if `.env.example` copied |
| `RETRIEVAL_SIMILARITY_THRESHOLD` | `0.45` | `.env.example` & `README` Phase 5.4 text state `0.50` | Threshold mismatch unless overridden per agent |
| CI Package List (`ci.yml`) | Requires `kokoro-onnx`, `onnxruntime`, `sentence-transformers`, `transformers`, `cryptography`, `pypdf`, `jsonschema` | `.github/workflows/ci.yml` omits these 7 packages from its manual `pip install` command | Remote GitHub Actions runs using `ci.yml` without `requirements.txt` will fail imports |
| CI Ruff Targets (`ci.yml`) | `README` documents `ruff check backend engine alembic tests load_tests experiments` | `ci.yml` only checks `backend tests load_tests engine` (skips `alembic`, `experiments`) | Lint issues in `alembic`/`experiments` go unchecked in GitHub Actions |

### 16.2 Core Environment Groups (`config.py`, 77 Settings Fields)
- **App & Auth:** `APP_HOST`, `APP_PORT`, `JWT_SECRET_KEY` (>=32 chars mandatory), `JWT_ALGORITHM=HS256`, `JWT_ACCESS_TOKEN_EXPIRE_MINUTES=15`, `REFRESH_TOKEN_EXPIRE_DAYS=7`, `VOICE_TICKET_EXPIRE_SECONDS=60`, `PUBLIC_REGISTRATION_ENABLED=false`, `COOKIE_SECURE=true`, `CORS_ALLOWED_ORIGINS`, `TRUST_PROXY_HEADERS=false`.
- **Rate Limits:** `RATE_LIMIT_ENABLED=true`, `RATE_LIMIT_LOGIN_PER_MINUTE=10`, `RATE_LIMIT_REGISTER_PER_MINUTE=5`, `RATE_LIMIT_REST_PER_MINUTE=120`, `RATE_LIMIT_INFERENCE_PER_MINUTE=30`, `RATE_LIMIT_WS_CONNECT_PER_MINUTE=20`, `RATE_LIMIT_WS_MAX_CONCURRENT_SESSIONS=4`, `RATE_LIMIT_WS_AUDIO_FRAMES_PER_SECOND=80`, `RATE_LIMIT_MAX_BUCKETS=10000`.
- **AI Runtime & Concurrency:** `MODEL_PROFILE="fast"`, `OLLAMA_URL="http://127.0.0.1:11434"`, `LLM_MODEL="qwen3:1.7b"`, `LLM_CONTEXT_SIZE=2048`, `LLM_THINK=false`, `STT_MODEL="base.en"`, `STT_DEVICE="auto"`, `TTS_RUNTIME="onnx"`, `TTS_VOICE="af_heart"`, `PRELOAD_MODELS_ON_STARTUP=false`, `WARMUP_MODELS_ON_LOAD=false`, `MAX_CONCURRENT_INFERENCE=1`, `PYTORCH_CPU_THREADS=8`, `PYTORCH_INTEROP_THREADS=1`.
- **Knowledge & Embeddings:** `KNOWLEDGE_STORAGE_DIR="data/knowledge_bases"`, `KNOWLEDGE_MAX_UPLOAD_BYTES=10485760`, `KNOWLEDGE_USER_QUOTA_BYTES=104857600`, `KNOWLEDGE_KB_QUOTA_BYTES=52428800`, `KNOWLEDGE_MAX_PDF_PAGES=100`, `KNOWLEDGE_CHUNK_TARGET_TOKENS=256`, `KNOWLEDGE_CHUNK_OVERLAP_TOKENS=32`, `KNOWLEDGE_CHUNK_MAX_TOKENS=450`, `EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"`, `EMBEDDING_DEVICE="cpu"`, `EMBEDDING_BATCH_SIZE=16`, `EMBEDDING_CPU_THREADS=4`.
- **Retrieval & RAG:** `RETRIEVAL_TOP_K_DEFAULT=3`, `RETRIEVAL_SIMILARITY_THRESHOLD=0.45`, `RETRIEVAL_CONTEXT_TOKEN_BUDGET=700`, `RETRIEVAL_MAX_EXACT_SEARCH_CHUNKS=25000`, `RETRIEVAL_CACHE_MAX_BYTES=33554432`, `RAG_DEFAULT_ENABLED=false`, `RAG_DEFAULT_POLICY="knowledge_only"`.
- **Tools, Credentials & SSRF:** `TOOLS_DEFAULT_ENABLED=false`, `TOOLS_MAX_CALLS_PER_TURN=3`, `TOOLS_MAX_ROUNDS=2`, `TOOLS_CONFIRMATION_EXPIRE_SECONDS=300`, `CREDENTIAL_ENCRYPTION_KEY=""` (fail-closed if empty), `HTTP_TOOLS_REQUIRE_HTTPS=true`, `HTTP_TOOLS_ALLOWED_PORTS=[443]`, `HTTP_TOOLS_ALLOW_HOSTS=[]`, `HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS=[]`, `HTTP_TOOLS_ALLOW_REDIRECTS=false`, `HTTP_TOOLS_MAX_RESPONSE_BYTES=262144`.

---

## SECTION 17 — EXPERIMENTS & BENCHMARK HARNESS INVENTORY

`experiments/` contains **18 Python files (3,760 lines)** separated cleanly from production (`pytest.ini` excludes `experiments/` via `norecursedirs`), all passing `ruff check` (`0cbfa8b`):

| Script | Lines | Role & Status |
| :--- | :---: | :--- |
| `phase58_benchmark.py` | 1,546 | Reproducible Phase 5.8 CLI suite (`--stage baseline-part1`, `stt-sweep`, `tts-sweep`, `rag`, `orch`, `e2e-ws`, `step8`) writing structured JSON reports to artifact/scratch paths |
| `northstar_mock_api.py` | 230 | Standalone synthetic FastAPI mock server (`127.0.0.1:8001`) for Phase 5.7/5.8 external API QA (`GET /orders/{id}`, `GET /appointments/availability`, `POST /appointments`, `POST /support/tickets`, idempotency) |
| `streaming_assistant.py` | 412 | Phase 3 multi-threaded local pipeline prototype (VAD -> Whisper -> Ollama -> SentenceBuffer -> Kokoro) |
| `continuous_assistant.py` | 299 | Phase 2 VAD-triggered continuous CLI assistant |
| `voice_assistant.py` | 293 | Phase 1 end-to-end single-turn CLI prototype |
| `test_vad.py` (125), `test_voice_pipeline.py` (132), `benchmark_llm.py` (104), `test_streaming.py` (93), `test_tts.py` (89), `debug_stt.py` (78), `test_conversation.py` (72), `test_stt.py` (64), `test_llm_buffer.py` (63), `test_llm_provider.py` (55), `test_audio.py` (42), `test_text_buffer.py` (40), `test_llm.py` (23) | 970 | Focused Phase 1–3 standalone diagnostic, streaming, thread-count, and buffer unit scripts |

---

## SECTION 18 — VERIFIED BENCHMARK RESULTS & PERFORMANCE EVOLUTION

All numbers below come **verbatim** from saved JSON artifacts (`phase58_reports/*.json`, `phase57_live_qa_report.json`, `phase58_eval_results.json`) generated on the project laptop (`Intel Core i5-12500H`, `16 GB RAM`, `NVIDIA RTX 3050 4 GB VRAM`, Windows, Python 3.12). Note that Windows battery power state visibly impacts CPU synthesis speed across runs (`1.296s` at `intra=4` plugged/warm vs `8.223s` during battery throttling).

### 18.1 End-to-End Voice Latency Trajectory (WebSocket Fast Profile)
Early Phase 4.9 regression (`19.43s` speech-end -> first playback on Whisper `small` + PyTorch Kokoro) was iteratively reduced through Phase 4 Completion (`kokoro-onnx` + `base.en`) and Phase 5.8 optimizations (`STT_DEVICE="auto"`, sentence splitting, tuned `SentenceBuffer(min=6, max=110, first_chunk_max_chars=60)`, `turn_id`-correlated telemetry):

| Benchmark Stage / Artifact | STT Median | LLM TTFT Median | LLM Total Median | Sentence Buffer | TTS 1st Chunk Median | Speech-End -> 1st Audio Sent | Turn Total Median | Negative Metrics |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 4.9 Pre-Optimization (Browser Report) | `7.79s` | `1.20s` | `1.98s` | `1.51s` | `10.06s` (PyTorch) | `19.43s` | `33.37s` | Present pre-5.8 |
| Phase 5.8 `ws_e2e_baseline.json` (5 warm turns) | `1.9124s` | `0.8539s` | `0.0s` *(clock bug)* | `1.0298s` | `2.5271s` | `0.0s` *(clock bug)* | `0.0s` *(bug)* | Pre-Step-7 bug |
| Phase 5.8 `ws_e2e_step2_stt.json` (5 warm turns) | `1.0471s` | `0.0755s` | `0.5784s` | `0.2139s` | `2.5337s` | `3.7866s` | `11.9256s` | `0` |
| **Phase 5.8 `ws_e2e_final.json` (5 warm turns)** | **`1.3301s`** | **`0.0588s`** | **`0.5687s`** | **`0.0157s`** | **`1.5329s`** | **`2.9653s`** | **`17.7283s`** | **`0`** |
| **Phase 5.8 `phase58_eval_results.json` Cond A (No RAG/Tools)** | `0.7775s` | `0.1285s` | `0.5201s` | — | `1.4765s` | **`2.7080s`** (`p95 2.7491s`) | `3.4893s` | `0` |
| **Cond B (RAG Only, No Tools)** | `0.8630s` | `0.1390s` | — | — | `1.6020s` | **`2.9920s`** (`p95 3.2570s`) | `3.7490s` | `0` |
| **Cond D (RAG + Tool Exec `search_knowledge_base`)** | `0.7480s` | — | — | — | `2.1750s` | **`3.8530s`** (`p95 3.8880s`) | `3.8640s` | `0` |

### 18.2 Phase 5.8 Component Sweeps (`step2_stt_sweep.json`, `step6_tts_sweep.json`, `rag_*.json`, `orch_*.json`)
- **STT Comparison (11-clip synthetic/mic corpus, warm 3.904s reference audio):**
  - `base.en` CPU (`t=4, beam=1`): median `1.6525s` (`baseline_part1` plugged: `0.6385s`), WER `12.50%`, Entity Exact-Match `86.36%`.
  - `base.en` **CUDA `int8_float16`** (`beam=1`): median **`0.2267s`** (`p95 0.2915s`), WER `11.57%`, Entity Exact-Match **`90.91%`**.
  - `small.en` CPU (`t=4, beam=1`): median `5.0947s`, WER `9.79%`, Entity Match `100.0%`.
  - `small` CPU (`t=4, beam=1`): median `4.9167s`, WER `8.86%`, Entity Match `100.0%`.
  - False speech rate on silence/noise clips across all tested rows: **`0.0%`**.
- **TTS Thread Sweep (`step6_tts_sweep.json`, `kokoro-onnx`):** `intra_op=4, inter_op=1` achieved best short synthesis median **`1.2958s`** (RTF `0.2838`, RSS `1038.6 MB`) vs `intra_op=2` (`1.8916s`), `intra_op=6` (`1.4520s`), and `intra_op=8` (`1.3388s`). *(Note: `step6_tts_after.json` later measured under heavy laptop power throttling showed `8.2230s`, RTF `1.8012`, demonstrating thermal/battery sensitivity.)*
- **RAG (`rag_baseline.json` -> `rag_step5_rag.json`):** Uncached retrieval **`25.3 ms -> 17.1 ms`**, cached **`3.0 ms -> 2.6 ms`**, `Recall@1` **`0.9091 -> 1.000`**, `Recall@3` **`0.9091 -> 1.000`**, `MRR` **`0.9091 -> 1.000`**, `factual_accuracy` **`0.9091 -> 1.000`**, `unknown_rejection_rate` **`1.000`**.
- **Tool Orchestration (`orch_baseline.json` -> `orch_step4_orch.json` / `orch_step4_orch2.json`):**
  - 50 Dev cases: Pass rate **`82% -> 92%` (`90%` in final tuning)**; Tool selection **`84% -> 94%` (`92%`)**; Median latency **`0.7945s -> 0.941s` / `0.9395s`**; Side effects without confirm: **`0`**.
  - 20 Held-out cases: Pass rate **`75% -> 80%`**; Tool selection **`80% -> 90%`**; Median latency **`0.8315s -> 0.6995s`**; Side effects without confirm: **`0`**.
- **Live 10-Scenario Real Integration Suite (`step8_10_scenarios.json` — CRITICAL AUDIT FINDING):**
  - **Passed (`6/10` components):** `s1_normal=true`, `s2_memory=true`, `s3_rag=true`, `s5_ext_read=true`, `s8_multi_intent=true`, `s9_ssrf_blocked=true`, `s10_cross_session_isolated=true` (`[200, 429]` concurrent lock test).
  - **Failed (`4` sub-checks):** `s4_builtin=false`, `s6_confirm_flow=false`, `s7_rag_plus_tool=false`, `s9_unk_ord_safe=false` — confirming that while deterministic orchestration tests pass 100%, live stochastic `qwen3:1.7b` model execution still fails certain combined/multi-turn/unknown-entity tool invocations in practice.

```mermaid
xychart-beta
    title "End-to-End Voice Latency Progression (Seconds)"
    x-axis ["Pre-4.9", "5.8-Base", "5.8-STT", "5.8-Final", "Cond-A"]
    y-axis "Latency (s)" 0 --> 20
    bar [19.43, 5.54, 3.79, 2.97, 2.71]
    line [7.79, 1.91, 1.05, 1.33, 0.78]
```
*(Bar = Speech-end to First Audio Sent in seconds; Line = Warm STT median in seconds. Pre-4.9/5.8-Base TTFA reflect historical reported/reconstructed baselines; 5.8-Final & Cond-A come directly from saved JSON reports.)*

---

## SECTION 19 — AUTOMATED TEST SUITE, CI & QUALITY VERIFICATION

Fresh read-only verification executed during this audit inside `c:\Users\hp\voice-ai-platform`:

| Check | Exact Command Run | Verified Output | Scope & Isolation |
| :--- | :--- | :--- | :--- |
| **Dependency Integrity** | `.\.venv\Scripts\python.exe -m pip check` | `No broken requirements found.` | Installed `.venv` (`Python 3.12.7`) |
| **Database Schema State** | `.\.venv\Scripts\alembic.exe current` | `834461ffc6ef (head)` | Read-only Alembic revision check |
| **Ruff Static Analysis** | `.\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments` | `All checks passed!` | All 157 Python files cleanly linted |
| **Automated Pytest Suite** | `.\.venv\Scripts\python.exe -m pytest tests -v` | **`129 passed in 85.10s (0:01:25)`** (`0 failed`, `0 skipped`) | **31 test files (`129` tests)** using isolated `tmp_path` SQLite DBs & mocked AI/HTTP providers (no real DB modified, no external side effects) |
| **GitHub Actions CI (`ci.yml`)** | *(Static inspection only — not run on GitHub runner)* | Inspecting [.github/workflows/ci.yml](file:///c:/Users/hp/voice-ai-platform/.github/workflows/ci.yml) | **WARNING:** Uses manual `pip install` list missing 7 Phase 4/5 packages; see Section 16 & 20 |

---

## SECTION 20 — KNOWN ISSUES, BUGS, TECHNICAL DEBT & DRIFT FINDINGS

1. **Missing `LICENSE` File (Legal/Distribution Gap):** Repo has zero `LICENSE` file while `README.md` brands it open-source and dependencies include `GPL-3.0` (`phonemizer`/`eSpeak NG`).
2. **Broken `.github/workflows/ci.yml` Dependency List:** Manual `pip install` omits `kokoro-onnx`, `onnxruntime`, `sentence-transformers`, `transformers`, `cryptography`, `pypdf`, `jsonschema`; remote CI pushes risk `ModuleNotFoundError`.
3. **`.env.example` vs `config.py` Drift:** Template still uses `STT_DEVICE=cpu`, `TTS_ONNX_INTRA_OP_THREADS=8`, `RETRIEVAL_SIMILARITY_THRESHOLD=0.50` vs `auto`, `4`, `0.45` in `config.py`.
4. **Live Qwen3 1.7B Combined/Tool Reliability (`step8_10_scenarios.json`):** `qwen3:1.7b` failed `s4_builtin`, `s6_confirm_flow`, `s7_rag_plus_tool`, and `s9_unk_ord_safe` in the live 10-scenario integration run (`phase58_eval_results` showed `76.67%` 30-case completion; `80%` held-out pass), skips trivial mental math, may output LaTeX around numbers unless stripped, and is not immune to echoing indirect prompt-injection strings verbally. Larger local models (`qwen3:4b`, `qwen2.5:3b`) are declared in schemas but **UNVERIFIED / unbenchmarked** due to failed download earlier.
5. **Half-Duplex Voice Only & Unverified Manual Browser Mic Clicks:** Mic frames are dropped while assistant speaks; real interactive browser microphone & Confirm/Reject UI DOM interactions require manual browser validation (**UNVERIFIED** end-to-end inside live browser without Playwright script—playground assets and REST/WS contracts are tested in `test_websocket.py`).
6. **Whisper ASR Sensitivity:** `base.en` is English-only and sensitive to hyphenated IDs/domain terms without `vocabulary_hints`; Hindi voice synthesis is unsupported (`tts_hindi_supported=False`).
7. **Single-Process MVP Constraints:** `VoiceTicketManager`, `InMemoryRateLimiter`, `MetricsCollector`, `SessionLockManager`, `KnowledgeCache`, `IngestionManager`, and SQLite cannot run multi-worker Uvicorn (`--workers > 1`) safely.
8. **No OCR for Scanned PDFs:** Image-only PDFs return an error cleanly.
9. **Local Windows Battery Throttling Variance:** TTS/STT performance degrades steeply on battery saver (`RTF 0.28 -> 1.80`).

---

## SECTION 21 — DEPLOYMENT, INFRASTRUCTURE & OPERATIONAL READINESS

- **Production Readiness Assessment:** Ready for **single-node local/self-hosted single-worker MVP deployment** on `127.0.0.1` (`uvicorn --workers 1`). **NOT ready** for multi-tenant public cloud scaling without Phase 6 upgrades (PostgreSQL, Redis shared rate limits/tickets/locks, Docker, external ingestion workers, KMS envelope encryption, HTTPS reverse proxy).
- **Missing Infra Artifacts:** No `Dockerfile`, `docker-compose.yml`, Kubernetes manifests, TLS proxy config, or Prometheus/OpenTelemetry exporters exist.
- **Data Persistence & Backup State:** Single `voiceai.db` file + `data/knowledge_bases/` directory + `.env` master secrets (`JWT_SECRET_KEY`, `CREDENTIAL_ENCRYPTION_KEY`). Refresh tokens, rate limit buckets, and WS tickets are partially/wholly in-memory except `refresh_tokens` DB table.

```mermaid
flowchart LR
    subgraph Current["Current Deployable Topology (Single-Node MVP)"]
        U["Uvicorn workers=1 (FastAPI + /playground + IngestionManager Thread)"]
        O["Local Ollama Daemon (127.0.0.1:11434 GPU)"]
        S[("SQLite + Local data/knowledge_bases")]
        U <--> O
        U <--> S
    end
    subgraph Phase6Target["Target Multi-Tenant Cloud Topology (Not Built)"]
        LB["TLS Reverse Proxy"] --> APIs["Stateless FastAPI Workers (N)"]
        APIs --> Redis[("Redis: Rate Limits, Tickets, Session Locks, Cache")]
        APIs --> PG[("PostgreSQL + pgvector / Object Storage")]
        APIs --> Queue["Celery/Worker Pods (Ingestion & Voice)"]
        Queue --> Egress["Isolated Egress Proxy & KMS"]
    end
```

---

## SECTION 22 — IMPLEMENTED VS PARTIAL VS EXPERIMENTAL VS MISSING FEATURE MATRIX

| Feature / Subsystem | Status | Evidence & Notes |
| :--- | :--- | :--- |
| FastAPI Modular Monolith, Lifespan, Health/Metrics | **Verified Complete** | `backend/main.py`, `routes/health.py`, `routes/metrics.py`, `129 passed` |
| Auth (JWT, Argon2id, Refresh Rotation, API Keys, Swagger Security) | **Verified Complete** | `security.py`, `dependencies.py`, `auth.py`, `api_keys.py`, `test_auth.py` |
| Agent CRUD, Profiles (`fast`/`balanced`/`high_accuracy`), Immutable Snapshots | **Verified Complete** | `agents.py`, `profiles.py`, `test_agents.py`, `test_sessions.py`, `test_profiles_and_onnx.py` |
| Real-Time WS Streaming (`16kHz->VAD->STT->LLM->SentenceBuffer->Kokoro ONNX->24kHz`) | **Verified Complete (Half-Duplex)** | `websocket.py`, `realtime_voice_service.py`, `ws_e2e_final.json` (`2.97s` TTFA) |
| Browser Voice Playground UI + AudioWorklet | **Implemented / UI E2E UNVERIFIED Live** | Tested HTML/JS/static serving (`test_websocket.py`); live interactive DOM mic test manual |
| KB CRUD, Private Storage, Quotas, `pypdf` Extraction, BGE Chunks & Vectors | **Verified Complete** | `knowledge_bases.py`, `documents.py`, `ingestion_manager.py`, `embedding_service.py` |
| Exact Cosine + Lexical Hybrid Semantic Retrieval & Real-Time RAG | **Verified Complete** | `vector_search_service.py`, `retrieval_service.py`, `rag_service.py`, `rag_step5_rag.json` |
| Native Ollama Tools, AST Builtins, `MultiFernet` Credentials, SSRF Pinning, Confirmation | **Implemented / Live Model Partial** | 100% deterministic security tests pass; live `qwen3:1.7b` failed 4/10 `step8` scenarios |
| Larger Quantized LLMs (`qwen3:4b`, `qwen2.5:3b`) | **Partial / Unverified** | Listed in `SUPPORTED_LLM_MODELS`; weights not pulled/benchmarked locally |
| Standalone CLI Prototypes (`experiments/`) | **Experimental** | `experiments/*.py` retained cleanly outside production imports |
| React / SaaS Dashboard, PostgreSQL, Redis, Docker, Telephony/SIP, OCR, Full-Duplex Barge-in | **Missing / Planned Phase 6+** | Zero implementation files in repo |

---

## SECTION 23 — LOCAL HARDWARE & PERFORMANCE CONSTRAINTS ANALYSIS

- **CPU (`i5-12500H`) vs RAM (`16 GB`) vs GPU (`RTX 3050 4 GB VRAM`):**
  - **VRAM Ceiling (`4 GB`):** Ollama `qwen3:1.7b` (~`1.4 GB`) + Faster Whisper `base.en` `int8_float16` leave tight headroom (~`1.5–2.0 GB`). Larger LLMs (`4B`+) or loading Whisper `medium`/`large-v3` on GPU risk OOM or PCIe swapping.
  - **RAM Contention (`16 GB`):** Concurrent PyTorch + CTranslate2 + ONNX + BGE pushed process RSS to `~1.19 GB` (`phase58_eval_results.json`), with available system RAM tight (`~1.26–1.57 GB` observed in benchmarks) alongside OS/IDE workloads. Choosing `kokoro-onnx` (`427 MB` vs `1074 MB` PyTorch) and single-slot `ModelManager` loading was essential.
  - **CPU Thread Tuning:** Capping `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `PYTORCH_INTEROP_THREADS=1`, and `TTS_ONNX_INTRA_OP_THREADS=4` prevents CTranslate2/ONNX/PyTorch thread oversubscription, while `IngestionManager` yields between embedding batches so voice turns aren't starved.

---

## SECTION 24 — DEVELOPER RESTART & SAFE OPERATIONS GUIDE

```powershell
# 1. Inspect environment & dependencies (non-destructive)
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\alembic.exe current
.\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments
.\.venv\Scripts\python.exe -m pytest tests -v

# 2. Ensure local Ollama is serving qwen3:1.7b
ollama list

# 3. Bootstrap first local admin user if DB is new (set JWT_SECRET_KEY >=32 chars in .env first!)
.\.venv\Scripts\python.exe -m backend.cli create-user --email admin@example.com --name "Admin" --admin

# 4. Run single-worker FastAPI server (set COOKIE_SECURE=false in .env for local HTTP)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```
- **URLs:** Swagger `/docs` | ReDoc `/redoc` | Browser Playground `http://127.0.0.1:8000/playground` | Health `/api/v1/health` & `/api/v1/health/ready`.
- **Safe Editing Boundaries:** Never change DB UUID `CHAR(32)` or `float32_le` embedding binary encoding without versioned migrations + re-indexing; keep `MAX_CONCURRENT_INFERENCE=1` on SQLite single-worker setups; keep `TRUST_PROXY_HEADERS=false` and `PUBLIC_REGISTRATION_ENABLED=false` unless behind verified reverse proxies.

---

## SECTION 25 — PHASE 6 READINESS & ARCHITECTURAL RECOMMENDATIONS

Before starting Phase 6 (Dashboard UI + Multi-Tenant Scale + Telephony), address five prerequisite foundations:
1. **Immediate Quick Fixes (1–2 Days):** Add an explicit open-source `LICENSE` file (clarifying Apache-2.0/MIT + `phonemizer` GPL-3.0 runtime notice), sync `.github/workflows/ci.yml` to install `requirements.txt` (or full Phase 5 packages) + lint `alembic`/`experiments`, and align `.env.example` defaults (`STT_DEVICE=auto`, `TTS_ONNX_INTRA_OP_THREADS=4`, `RETRIEVAL_SIMILARITY_THRESHOLD=0.45`).
2. **Model Accuracy & Validation Closeout:** Benchmark `qwen3:4b` or `qwen2.5:3b` (once downloaded) against the 4 failed `step8_10_scenarios` cases; run a scripted Chrome UI verification of Playground Confirm/Reject & mic flow.
3. **Phase 6 Core Infrastructure Upgrades:** Introduce PostgreSQL + Alembic compatibility pass (`pgvector` optional), Redis-backed `InMemoryRateLimiter` / `VoiceTicketManager` / `SessionLockManager` / `KnowledgeCache` to unlock `--workers > 1`, containerized multi-service `Dockerfile`/`docker-compose.yml`, and a standalone React/Next.js tenant dashboard consuming existing `/api/v1/*` APIs cleanly.
4. **Voice UX Evolution:** Full-duplex barge-in cancellation (`active_cancel_event`) paired with client Acoustic Echo Cancellation (AEC), optional OCR ingestion (`pytesseract`/`pdf2image`), and cloud egress proxy isolation for untrusted external HTTP tool webhooks.

---

## SECTION 26 — MASTER PROJECT CONTEXT SUMMARY REFERENCE

A standalone, self-contained **4,500–8,000 word handover prompt (`OMNIPLAY_CHATGPT_HANDOVER.md`)** and an actionable **`OMNIPLAY_PENDING_ROADMAP.md`** accompany this audit inside `docs/audit/` so development can resume seamlessly in any new architectural session without losing historical invariants, schema contracts, security guarantees, or measured latency baselines.
