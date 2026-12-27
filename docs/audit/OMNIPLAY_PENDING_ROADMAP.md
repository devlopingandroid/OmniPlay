# OmniPlay – Pending Tasks, Technical Debt & Phase 6+ Roadmap

**Baseline Commit:** `52c10e5` (`main`) | **Verified Tests:** `129 passed in 85.10s` | **Alembic Head:** `834461ffc6ef`  
**Audit Date:** 2026-12-25

This document separates verified **pending/unresolved work from Phases 1–5.8**, **documented original future roadmap items** (from [README.md](file:///c:/Users/hp/voice-ai-platform/README.md) & code comments), and **architecturally recommended Phase 6+ evolution**, specifying dependencies, affected files, effort, and acceptance criteria.

---

## 1. Immediate Repository Hygiene & Pre-Phase-6 Bug Fixes (High Priority)

| ID | Issue / Gap | Evidence & Root Cause | Target Files | Dependencies | Effort | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **HYG-1** | **Broken GitHub Actions CI dependency list** | [.github/workflows/ci.yml](file:///c:/Users/hp/voice-ai-platform/.github/workflows/ci.yml#L27-L38) manually installs a Phase 4 subset, omitting `kokoro-onnx`, `onnxruntime`, `sentence-transformers`, `transformers`, `cryptography`, `pypdf`, and `jsonschema`; Ruff check also omits `alembic` and `experiments`. | `.github/workflows/ci.yml` | None | **S (1–2h)** | CI workflow installs all required packages (or uses `requirements.txt` with CPU torch index), runs `ruff check backend engine alembic tests load_tests experiments`, Alembic roundtrip, and `129+` pytest tests green on GitHub runner. |
| **HYG-2** | **`.env.example` & `README.md` default drift** | [.env.example](file:///c:/Users/hp/voice-ai-platform/.env.example) lists `STT_DEVICE=cpu`, `TTS_ONNX_INTRA_OP_THREADS=8`, `RETRIEVAL_SIMILARITY_THRESHOLD=0.50`, whereas [config.py](file:///c:/Users/hp/voice-ai-platform/backend/core/config.py) defaults to `auto`, `4`, and `0.45`. | `.env.example`, `README.md` | None | **S (1h)** | Every default value in `.env.example` and `README.md` configuration tables matches `Settings` defaults in `backend/core/config.py` verbatim. |
| **HYG-3** | **Missing repository `LICENSE` file** | Root has no `LICENSE` file despite open-source framing in `README.md`; runtime uses `phonemizer`/`eSpeak NG` (`GPL-3.0`). | `LICENSE`, `README.md` | Owner license decision (MIT/Apache-2.0 + GPL-3.0 dependency notice) | **S (1h)** | Valid `LICENSE` committed at repo root + explicit third-party license attribution file/section acknowledging Kokoro (`Apache-2.0`), Whisper (`MIT`), and `phonemizer`/`eSpeak NG` (`GPL-3.0`). |

---

## 2. Unfinished Phase 5.8 Verifications & Model Reliability Work

| ID | Unfinished / Partially Verified Work | Observed Evidence | Target Files | Dependencies | Effort | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **P58-1** | **Qwen3 1.7B live integration failures (`step8_10_scenarios.json`)** | In `step8_10_scenarios.json`, live `qwen3:1.7b` failed `s4_builtin`, `s6_confirm_flow`, `s7_rag_plus_tool`, and `s9_unk_ord_safe` (even though mocked unit tests pass and isolated `phase57` QA passed confirmation). Also skips trivial mental arithmetic (`18% of 500`) and occasionally outputs spoken LaTeX. | `backend/services/agent_orchestrator.py`, `backend/services/rag_context_builder.py`, `experiments/phase58_benchmark.py` | Local Ollama + `qwen3:1.7b` | **M (1–3d)** | Deterministic voice-friendly post-filter strips LaTeX (`$...$`); tool/RAG prompt improvements + schema refinement raise `step8_10_scenarios.json` pass rate to **10/10** with `0` unconfirmed side effects. |
| **P58-2** | **Benchmark alternative compact LLMs (`qwen3:4b`, `qwen2.5:3b`)** | Both models are allowlisted in `SUPPORTED_LLM_MODELS` ([schemas/agent.py](file:///c:/Users/hp/voice-ai-platform/backend/schemas/agent.py#L22-L28)), but `qwen3:4b` failed download earlier and `qwen2.5:3b` was never benchmarked. | `experiments/phase58_benchmark.py`, `backend/core/profiles.py`, `README.md` | Free disk + 4 GB VRAM budget verification | **M (1–2d)** | Recorded JSON benchmark (TTFT, total latency, VRAM MiB alongside Whisper CUDA, dev/heldout tool accuracy) saved and evaluated before any default change. |
| **P58-3** | **Manual Chrome Browser Playground E2E verification** | Interactive microphone audio capture, `AudioWorklet` resampling, Confirm/Reject button clicks, and live §38 metric rendering were not automated via Playwright/browser test (**UNVERIFIED** end-to-end in live Chrome). | `frontend/playground/app.js`, optional Playwright smoke test | Running Uvicorn `127.0.0.1:8000` + Chrome | **S (0.5d)** | Documented or automated Chrome verification passing login, agent profile update, WS audio roundtrip, RAG source cards, and live Confirm/Reject button execution. |

---

## 3. Documented Original Limitations vs Phase 6 Architectural Roadmap

Items explicitly deferred as out-of-scope or known limitations inside [README.md](file:///c:/Users/hp/voice-ai-platform/README.md) alongside architecturally required multi-tenant scaling work:

| Phase / Track | Work Item | Source Classification | Primary Affected Modules | Key Dependencies | Effort | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **Phase 6.1** | **Containerization & Dev Stack (`Dockerfile`, `docker-compose.yml`)** | Architectural Proposal (Operational prerequisite) | New `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `config.py` | None | **M (2–3d)** | Single-command Compose stack boots API + Ollama/external host + persistent volumes reproducibly with healthchecks. |
| **Phase 6.2** | **PostgreSQL & Distributed Shared State (Redis)** | Documented Limitation (`README.md` Phase 4.9 / 5.8) | `database.py`, `alembic/`, `rate_limiter.py`, `voice_ticket_service.py`, `session_service.py`, `knowledge_cache.py` | PostgreSQL, Redis | **L (1–2w)** | Remove `--workers 1` lock: Redis-backed rate limits, WS voice tickets, session turn locks, and KB cache invalidation pub/sub across >= 2 Uvicorn workers; Alembic cleanly targets PostgreSQL. |
| **Phase 6.3** | **Out-of-Process Document Ingestion Worker & Object Storage** | Documented Limitation (`README.md` Phase 5.3 / 5.8) | `ingestion_manager.py`, `storage_service.py`, new worker entrypoint | Redis / Celery / Dramatiq, optional S3/MinIO | **L (1w)** | Uploading large batches never contends for voice CPU threads in the API process; interrupted jobs resume idempotently without single-node filesystem lock. |
| **Phase 6.4** | **Web Management Dashboard UI (React / Next.js)** | Explicitly deferred in `README.md` Phase 5.6 ("React dashboard excluded") | New `frontend/dashboard/` app consuming `/api/v1/*` | Phase 4–5 REST & WS APIs | **XL (2–4w)** | Tenant web console for Login/API Keys, Agent Builder, KB Document Upload & Chunk Viewer, Tool & Credential Manager, Session Transcripts/Audit Logs, and Live Metrics. |
| **Phase 6.5** | **Scanned PDF OCR & Multilingual Embedding/TTS** | Documented Limitation (`README.md` Phase 5.3 & Phase 4 Completion) | `text_extractor.py`, `engine/embeddings.py`, `vector_search_service.py`, `profiles.py` | `pytesseract`/OCR engine, multilingual embeddings, multi-lang TTS engine | **L (1–2w)** | Scanned PDFs extract cleanly under page/CPU caps; versioned `document_embeddings` supports Hindi/multilingual retrieval and matching multilingual TTS synthesis. |
| **Phase 6.6** | **Full-Duplex Barge-In & Acoustic Echo Cancellation (AEC)** | Documented Limitation (`README.md` Phase 4.6–4.7) | `websocket.py`, `realtime_voice_service.py`, `audio-worklet.js`, `app.js` | WebRTC AEC / RNNoise / VAD interrupt | **L (1–2w)** | User speech during assistant playback triggers `active_cancel_event`, halts browser playback buffer immediately, cancels queued TTS chunks, and begins next STT turn smoothly. |
| **Phase 6.7** | **Telephony / SIP / WebRTC Trunks & Python/JS SDKs** | Architectural Vision (Vapi/Retell parity) | New telephony gateway + `sdk/` packages | LiveKit / Twilio / SIP provider | **XL (3–4w)** | Inbound/outbound SIP/WebRTC audio streams bridge seamlessly into `execute_realtime_voice_turn`; typed client SDK wraps auth, sessions, and WS streaming. |

---

## 4. Open Decisions Requiring Owner Input Before Phase 6 Begins

1. **License Choice:** Decide whether OmniPlay itself will be licensed under **Apache-2.0** or **MIT**, and confirm how `phonemizer`/`eSpeak NG` (**GPL-3.0**) dependency isolation or replacement (e.g., non-GPL phonemizer alternative) will be handled before public distribution.
2. **LLM Default Trade-off on 4 GB VRAM:** Decide whether to upgrade the default model for higher tool reliability (`qwen3:4b` or `qwen2.5:3b`, potentially sacrificing TTS/STT VRAM headroom) vs keeping `qwen3:1.7b` ultra-fast default and tightening structured tool prompts/post-processing.
3. **Phase 6 Sequencing Priority:** Confirm whether **Dashboard UI (`Phase 6.4`)** or **PostgreSQL/Redis/Docker Multi-Worker Infrastructure (`Phase 6.1–6.2`)** should be built first after closing `HYG-1..3` and `P58-1..3`.
