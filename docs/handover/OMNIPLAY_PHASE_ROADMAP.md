# OmniPlay — Development History & Phase 6+ Roadmap

**Baseline Tracked:** Git commits `25cb27a` (Phase 1 start) -> `367dce3` (Phase 5.10 end, `42` commits on `main`).

---

## 1. Reconstructed Development History (Phase 1 -> Phase 5.10)

| Phase | Commit Span | Planned & Executed Scope | Key Decisions & Deviations | Verification State |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1 — Local Pipeline Experiments** | `25cb27a`..`80b5c19` | Mic capture, Whisper STT diagnostic, Ollama Qwen streaming TTFT, Kokoro TTS synthesis, interactive voice loop prototype (`experiments/`). | Kept local-first free open-weights stack (Whisper + Ollama + Kokoro + Silero). | Complete (`experiments/test_*.py`) |
| **Phase 2 & 3 — Modular `engine/` & Thread Tuning** | `c8338e7`..`9101fc8` | Extracted [`engine/`](file:///c:/Users/hp/voice-ai-platform/engine/) (`audio.py`, `llm.py`, `tts.py`, `vad.py`, `text_buffer.py`); built multi-threaded `streaming_assistant.py`; tuned OpenMP/MKL/PyTorch thread contention. | Decoupled `engine/` cleanly from FastAPI so models/buffers stay testable offline. | Complete |
| **Phase 4.1–4.4 — FastAPI Core, DB, Agents & Inference REST** | `f62386d`..`2aa9932` | `backend/` modular monolith, Pydantic `Settings`, SQLite + SQLAlchemy 2.x, Alembic `ec72d260c02b`, `/agents`, `ModelManager`, `/stt`, `/tts`, `/chat`, `/chat/stream` SSE, `/voice`, `/health/*`, `/models`. | Sync SQLAlchemy + `ThreadPoolExecutor` + `BoundedSemaphore(MAX_CONCURRENT_INFERENCE=1)` chosen over naive async concurrency to protect 4 GB VRAM. | Complete (`test_database.py`, `test_agents.py`, `test_model_manager.py`, `test_inference.py`) |
| **Phase 4.5–4.7 — Stateful Sessions, Context, WS & Playground** | `97ed19e` | Immutable `sessions.snapshot_*` + deterministic `messages.sequence_number` (`f1abeb96c594`), `ContextManager`, `WS /ws/voice/{session_id}`, `StreamingAudioBuffer`, `realtime_voice_service.py`, AudioWorklet playground (`frontend/playground/`). | Half-duplex turn locking chosen first (muting incoming mic during playback) instead of complex acoustic echo cancellation. | Complete (`test_sessions.py`, `test_conversation.py`, `test_websocket.py`, `test_realtime_voice.py`) |
| **Phase 4.8–4.9a — Auth, RBAC, Rate Limiting, Metrics & CI** | `0ed120c` | `users`, `api_keys`, `refresh_tokens`, `agents.owner_id` (`66a32a013e1d`), Argon2id, JWT + Swagger `HTTPBearer` & `X-API-Key`, single-use `VoiceTicketManager`, `InMemoryRateLimiter`, `MetricsCollector`, Locust, GitHub CI. | Refused auto-claiming unowned pre-4.8 agents (`owner_id=NULL`); added `backend.cli assign-legacy-agents`. | Complete (`test_auth.py`, `test_authorization.py`, `test_hardening.py`) |
| **Phase 4.9b & Phase 4 Completion — Latency Fix, ONNX & Profiles** | `155dfc7`..`240833d` | Fixed CPU thread regression (`OMP_WAIT_POLICY=PASSIVE`), added `ONNXTTSProvider` (`engine/tts_onnx.py`), `fast`/`balanced`/`high_accuracy` profiles (`cae679a99cf2`), `vocabulary_hints`, hallucination filter, assistant identity boundary. | Switched Fast profile default from PyTorch Kokoro to Kokoro ONNX + `base.en`, cutting RSS from ~1074 MB to ~427 MB and latency dramatically. | Complete (`test_profiles_and_onnx.py`) |
| **Phases 5.1–5.5 — Knowledge Bases, Ingestion & Local RAG** | Part of `4a60c43` | KBs/documents/agent links (`dac029e7956b`), private upload storage + SHA-256 dedup + quotas, `pypdf`/UTF-8 extraction, WordPiece chunking, `BAAI/bge-small-en-v1.5` 384-d `float32_le` SQLite BLOBs (`d8eab9ef88af`), `IngestionManager`, `KnowledgeCache`, `VectorSearchService`, `rag_service.py`, `agents.rag_*` (`68fd4aaadc0f`). | Exact cosine in NumPy + lexical keyword boost inside SQLite rather than adding external Qdrant/Chroma server; skipped OCR for scanned PDFs (`ScannedPDFError`). | Complete (`11` dedicated KB/doc/embedding/RAG test modules) |
| **Phases 5.6–5.8 — Native Tools, SSRF HTTP, Confirmations & Tuning** | `4a60c43`..`52c10e5` | Native Ollama tool calls, 5 AST builtins, `MultiFernet` `tool_credentials`, DNS-pinned SSRF `http_tool_service.py`, single-use confirmations (`834461ffc6ef`), `northstar_mock_api.py`, Phase 5.8 tuning (`STT_DEVICE=auto` CUDA, ONNX `intra_op=4`, threshold `0.45`, recursive secret redaction). | Zero code eval; mandatory human confirmation on side effects (`arguments_hash` + atomic UPDATE claim). Reversed earlier `intra_op=8` -> `4` and `STT_DEVICE=cpu` -> `auto`. | Complete (`test_tools*.py`, `test_http_tools.py`, `test_agent_orchestrator.py`, `test_phase58_hardening.py`) |
| **Phase 5.9 — Stabilization, Config Parity & Voice Normalization** | `1aa5c78` | Fixed CI (`requirements.txt`, CPU torch, full Ruff paths), added `; sys_platform == "win32"` markers, synced `.env.example` (135 keys), created `THIRD_PARTY_LICENSE_INVENTORY.md`, hardened orchestrator placeholder guards, built `engine/voice_normalization.py` (`$90$` math vs `$90`), fixed `s4_builtin` & `s6_confirm_flow`. | Kept formatting intact in stored DB messages/REST responses and normalized only TTS input strings. | Complete (`139 passed` locally; remote Ubuntu CI run `UNVERIFIED`) |
| **Phase 5.10 — Local LLM Benchmarking & Evaluation Suite** | `bbb49ab`..`367dce3` | Built `experiments/phase510/` modular suite + datasets (`40` conv, `25` RAG, `18` Hindi/Hinglish) + WebSocket Conditions A–G + isolated Task 12 optimization experiments + full `qwen3:1.7b` baseline report (`72.78/100` under battery Conditions A–G). | **Refrained from unapproved multi-GB weight pulls:** `qwen2.5:3b` (Non-Commercial license!) and `qwen3:4b` (`Apache-2.0`) marked strictly `UNVERIFIED` pending explicit user download approval (`~4.4 GB`). Kept `qwen3:1.7b` unchanged as production default. | **Partially Complete** (`qwen3:1.7b` done; `qwen2.5:3b`/`qwen3:4b` pending pull approval) |

---

## 2. Phase 6+ Roadmap (Sequenced Safely After Pre-Phase-6 Technical Debt)

*Every item below avoids re-implementing features already finished in Phases 1–5.10 and separates mandatory stabilization/legal debt from new capabilities.*

### Track 0 — Immediate Pre-Phase-6 Closure (Mandatory Before Public Release or UI Work)
- **Objective:** Resolve open legal, evaluation, and runtime hygiene gaps before building Phase 6 infrastructure/UI.
- **Tasks:**
  1. Adopt root `LICENSE` (`Apache-2.0` or `MIT` decision) and address `phonemizer`/`eSpeak NG` (`GPL-3.0`) redistribution strategy (`THIRD_PARTY_LICENSE_INVENTORY.md`).
  2. Obtain owner download approval to benchmark **`qwen3:4b`** (`~2.5 GB`, `Apache-2.0`) — and optionally `qwen2.5:3b` — via `experiments/phase510/benchmark_runner.py --resume` on **AC power**, deciding whether to add a `high_intelligence` profile in `backend/core/profiles.py`.
  3. Wire a periodic retention cleanup job or CLI task using existing `Settings.TOOLS_EXECUTION_RETENTION_DAYS=30`.
  4. Verify `.github/workflows/ci.yml` passes cleanly on a real GitHub Actions `ubuntu-latest` push/PR event and add optional headless Playwright playground verification.
- **Complexity:** Small–Medium | **Priority:** **P0** | **Acceptance Criteria:** Green remote CI + completed `qwen3:4b` comparison + root `LICENSE` committed + retention cleanup tested.

### Phase 6.1 — Containerization & Reproducible Self-Hosted Packaging
- **Objective:** Replace manual `.venv` + manual weight curl steps with deterministic multi-service local deployment.
- **Features:** Multi-stage CPU/CUDA `Dockerfile`, `docker-compose.yml` (`api`, `ollama` service or host bridge, persistent volumes for DB/KB storage/model caches), `.dockerignore`, model bootstrap init script for `kokoro-onnx` & `BGE`.
- **Dependencies:** Track 0 (`LICENSE` & dependency compatibility verified on Linux).
- **Architectural Changes:** Move relative SQLite/model paths cleanly behind `/data` & `/models` mount points via env vars; run `alembic upgrade head` in container entrypoint before Uvicorn.
- **Complexity:** Medium (`2–3 days`) | **Priority:** **P1**
- **Acceptance & Testing:** Fresh `docker compose up` initializes Alembic `834461ffc6ef`, passes `/api/v1/health/ready`, and executes mocked `pytest` inside container.

### Phase 6.2 — PostgreSQL + Redis Multi-Worker Scale-Out
- **Objective:** Lift the single-worker (`--workers 1`) ceiling cleanly so multiple API workers share state safely.
- **Features:** Verified PostgreSQL 16 backend, Redis-backed `InMemoryRateLimiter`, shared single-use `VoiceTicketManager`, distributed `SessionLockManager`, and Redis pub/sub invalidation for `KnowledgeCache` (plus optional `pgvector` bridge in `VectorSearchService` when chunk counts exceed `25,000`).
- **Dependencies:** Phase 6.1 (Docker/Compose orchestration).
- **Architectural Changes:** Refactor `InMemoryRateLimiter`, `VoiceTicketManager`, `SessionLockManager`, and `MetricsCollector` behind clean backend interfaces (`memory` for local single-node dev, `redis` for multi-worker production).
- **Complexity:** Large (`1–2 weeks`) | **Priority:** **P1**
- **Acceptance & Testing:** Alembic `upgrade head` -> `downgrade base` passes against PostgreSQL; multi-worker test confirms voice ticket replay blocked across worker A/B and rate limits aggregate cleanly across workers.

### Phase 6.3 — Out-of-Process Ingestion Worker & Object Storage Abstraction
- **Objective:** Isolate heavy document extraction/chunking/embedding CPU bursts from real-time voice workers.
- **Features:** Redis-backed task queue (e.g., Dramatiq/ARQ/Celery) replacing in-process `IngestionManager`, plus optional S3/MinIO backend implementing existing `storage_service.py` guarantees.
- **Dependencies:** Phase 6.2 (PostgreSQL + Redis).
- **Complexity:** Large (`1 week`) | **Priority:** **P2**
- **Acceptance & Testing:** Bulk 50-PDF ingestion runs concurrently while WebSocket voice P95 latency stays within `<5%` variance of idle baseline.

### Phase 6.4 — Multi-Page Web Management Dashboard (React / TypeScript)
- **Objective:** Replace Swagger-dependent tenant administration with a complete self-hosted developer/ops console while preserving `/playground`.
- **Features:** Login/Account management, Developer API Key CRUD UI, Agent Builder (profile selector, prompts, `vocabulary_hints`, RAG & Tool toggles), KB Upload & Document Status/Chunk Inspector, Credential Vault UI, Tool Registry + Confirmation Queue Audit UI, and Live Metrics/Latency Dashboard.
- **Dependencies:** Phase 5 REST & WebSocket APIs (already complete).
- **Architectural Changes:** CORS origin/static asset build config (`frontend/dashboard/`), optional CSRF hardening on cookie refresh endpoints when serving SPA from separate dev/prod origin.
- **Complexity:** Extra Large (`2–4 weeks`) | **Priority:** **P1** (can parallelize alongside 6.1/6.2)
- **Acceptance & Testing:** Playwright E2E suite verifying agent creation -> KB upload -> tool registration -> voice session -> confirmation approve/reject flows cleanly.

### Phase 6.5 — Full-Duplex Barge-In, AEC & Multilingual Speech Parity
- **Objective:** Upgrade voice interaction UX to commercial parity (interruptible assistant speech + multilingual STT/RAG/TTS).
- **Features:** Live VAD monitoring *during* `speaking` state (`active_cancel_event.set()` + Web Audio source `.stop()` flush), browser WebRTC echo suppression tuning, optional OCR (`pytesseract`/PaddleOCR) for scanned PDFs, multilingual embedding option (`bge-m3` / MiniLM), and non-GPL or multi-language Hindi TTS integration.
- **Dependencies:** Phase 6.2/6.3 (optional offloading for heavier models) + GPL-3.0 G2P resolution.
- **Complexity:** Large (`1–2 weeks`) | **Priority:** **P2**
- **Acceptance & Testing:** Simulated interruption mid-TTS halts output within `<= 250 ms` and starts new transcription cleanly without stale audio overlap; scanned PDF test ingests cleanly; Hindi speech test produces valid Hindi TTS audio.

### Phase 6.6 — Telephony / WebRTC Gateways & Official SDKs
- **Objective:** Bridge OmniPlay agents to phone networks (SIP / Twilio / LiveKit) and developer apps.
- **Features:** Telephony audio bridge (`8 kHz mulaw` <-> `16 kHz PCM16` resampling + SIP/WebRTC ingress adapter) feeding `execute_realtime_voice_turn`, webhook event emitters, and typed Python/TypeScript client SDKs.
- **Dependencies:** Phases 6.2 + 6.5 (multi-worker & barge-in reliability).
- **Complexity:** Extra Large (`3–4 weeks`) | **Priority:** **P3**
- **Acceptance & Testing:** Simulated SIP/WebRTC media stream integration test verifying call setup, turn execution, barge-in, tool confirmation, and clean hangup persistence.
