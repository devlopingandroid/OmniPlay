# OmniPlay — Master Project Context

**Project:** OmniPlay — Open Voice AI Agent Platform (`APP_NAME="Voice AI Platform"`, `APP_VERSION="0.1.0"`)  
**Repository:** `https://github.com/devlopingandroid/OmniPlay.git`  
**Local Workspace:** `c:\Users\hp\voice-ai-platform`  
**Current Branch / HEAD:** `main` @ `367dce3` (`origin/main` synchronized as of `2026-12-29 23:59:52 +05:30`)  
**Alembic Schema Head:** `834461ffc6ef` (`8` migrations total)  
**Verified Automated Suite:** `139 passed in 242.36s` (`0` failed, `0` skipped, `ruff check` clean, `pip check` clean)

---

## 1. Project Identity, Vision & Architectural Scope

OmniPlay is an open-source, self-hosted, local-first **modular monolith** Voice AI Agent Platform inspired by commercial platforms **Vapi**, **Retell AI**, and **OmniDimension**. Its goal is to let developers and organizations run custom AI voice agents end-to-end on consumer hardware (or self-hosted servers) without mandatory cloud STT/LLM/TTS billing:

- **Configurable Multi-Tenant Agents:** Persistent personas, temperature/token limits, model profiles (`fast`, `balanced`, `high_accuracy`, `custom`), STT vocabulary hints, RAG policies, and tool-execution policies.
- **Real-Time Half-Duplex Streaming Voice (`WS /ws/voice/{session_id}`):** Browser `AudioWorklet` downsampling to `16 kHz` mono PCM16 -> Silero VAD -> Faster Whisper STT -> Optional RAG retrieval + native LLM tool calling (`Ollama` / `qwen3:1.7b`) -> `SentenceBuffer` + speech normalization -> Kokoro ONNX (or PyTorch fallback) TTS -> `24 kHz` binary WebSocket frames + Web Audio playback.
- **Private Local RAG:** PDF (`pypdf`), TXT, and Markdown ingestion -> HuggingFace WordPiece chunking -> `BAAI/bge-small-en-v1.5` CPU embeddings (`384-d`) -> SQLite `float32_le` BLOBs + NumPy exact cosine search + lexical term boost -> Prompt-injection-delimited evidence blocks (`[UNTRUSTED_KNOWLEDGE_EVIDENCE]`).
- **Guarded Native Tool Calling & Human Confirmation:** Ollama native structured `tools` JSON schema validation -> AST-safe built-in utilities + `MultiFernet`-encrypted credentials + DNS-pinned SSRF-hardened external HTTP/Webhook calls -> Mandatory single-use human confirmation gates (`confirm_side_effects` / `confirm_all` / `read_only_only`).

**Self-Hosting Boundary Today:** Currently single-process (`uvicorn --workers 1`) using SQLite (`voiceai.db`), private local disk (`data/knowledge_bases/`), and in-memory concurrency/rate-limit/ticket stores (`VoiceTicketManager`, `InMemoryRateLimiter`, `SessionLockManager`, `IngestionManager`, `KnowledgeCache`).

---

## 2. Repository Layout & Code Volume

Counted directly from workspace (`230` tracked/project files excluding `.venv/`, `.git/`, caches, `models/`, and `data/`):

| Directory / File | Files | Text LOC | Primary Responsibility |
| :--- | :---: | :---: | :--- |
| [`backend/`](file:///c:/Users/hp/voice-ai-platform/backend/) | `86` | `21,799` | FastAPI app (`main.py`), core config/auth/DB/rate-limiter/metrics, `15` ORM models, Pydantic schemas, `17` API routers, `20+` services, admin CLI (`cli.py`) |
| [`engine/`](file:///c:/Users/hp/voice-ai-platform/engine/) | `11` | `2,540` | Hardware/transport-neutral inference providers (`vad.py`, `stt.py`, `llm.py`, `tts.py`, `tts_onnx.py`, `embeddings.py`, `text_buffer.py`, `voice_normalization.py`, `tool_calling.py`, `audio.py`) |
| [`alembic/`](file:///c:/Users/hp/voice-ai-platform/alembic/) | `11` | `874` | `8` incremental SQLite/SQLAlchemy schema migrations (`ec72d260c02b` -> `834461ffc6ef`) |
| [`frontend/playground/`](file:///c:/Users/hp/voice-ai-platform/frontend/playground/) | `4` | `2,496` | Vanilla JS WebSocket voice playground (`index.html`, `app.js`, `audio-worklet.js`, `styles.css`) |
| [`tests/`](file:///c:/Users/hp/voice-ai-platform/tests/) | `37` | `11,340` | Isolated mocked & E2E pytest suites (`139` passing tests across DB, auth, agents, RAG, tools, WS, profiles, hardening) |
| [`experiments/`](file:///c:/Users/hp/voice-ai-platform/experiments/) | `50` | `6,834` | Early Phase 1–3 prototypes, `northstar_mock_api.py`, Phase 5.8/5.9 benchmarks, Phase 5.10 modular LLM benchmark suite + results |
| [`load_tests/`](file:///c:/Users/hp/voice-ai-platform/load_tests/) | `1` | `114` | Locust HTTP API load test (`VoiceAIPlatformUser`) |
| [`docs/`](file:///c:/Users/hp/voice-ai-platform/docs/) | `20` | `1,851` | Audits, third-party license inventory, Phase 5.9 & 5.10 engineering/benchmark reports |

---

## 3. Verified Technology Stack

| Layer | Technology & Version (from `requirements.txt` / runtime) | Key Runtime Role |
| :--- | :--- | :--- |
| **Web Framework / ASGI** | `fastapi==0.167.0`, `starlette==1.10.0`, `uvicorn==0.56.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.4` | REST CRUD/Inference, SSE chat streaming, WebSocket voice endpoint, Swagger OpenAPI (`/docs`) |
| **Database & Migrations** | `SQLAlchemy==2.1.10`, `alembic==1.20.1`, SQLite (`voiceai.db` default) | Sync ORM persistence with SQLite `PRAGMA foreign_keys=ON` and `CheckConstraint` validation |
| **Authentication & Crypto** | `PyJWT==2.15.1`, `pwdlib==0.4.2` (`argon2-cffi==25.1.0`), `cryptography==51.0.1` (`MultiFernet`), `email-validator==2.4.0` | Argon2id password hashes, HS256/384/512 JWTs, SHA-256 API keys/refresh tokens, Fernet credential vault |
| **STT** | `faster-whisper==1.2.1`, `ctranslate2==4.9.2` | `base.en` (default, `beam=1`, `auto` -> CUDA `int8_float16` or CPU `int8`), `small` multilingual (`beam=3`) |
| **VAD** | `silero-vad==6.3`, `torch==2.15.0` | Per-connection `VADSession` state (`512` samples @ `16 kHz`, `threshold=0.5`, `silence_ms=500`, `pre_buffer_frames=10`) |
| **LLM** | Local `Ollama` (`0.40.26` verified), `qwen3:1.7b` (`Q4_K_M`, `2.0B`, `think=false`, `ctx=2048`), `httpx==0.29.0` | Stateless/tool-capable streaming chat (`keep_alive=15m`, persistent HTTP pool) |
| **TTS** | `kokoro-onnx==0.6.1` (`onnxruntime==1.32.0`, `CPUExecutionProvider`, `intra_op=4`) + `kokoro==0.9.4` PyTorch fallback, `phonemizer`, `espeakng-loader` | `24 kHz` PCM synthesis, sentence-level streaming chunks, voice `af_heart` |
| **RAG & Documents** | `sentence-transformers==6.3.0`, `transformers==5.27.0`, `pypdf==7.3.1`, `numpy==2.5.5` | `BAAI/bge-small-en-v1.5` (`384-d`, CPU), exact NumPy cosine + lexical keyword boost |
| **Validation & QA** | `jsonschema==4.26.0`, `pytest==9.2.0`, `ruff==0.17.7`, `locust==2.48.0`, `.github/workflows/ci.yml` | Draft-2020-12 schema checks, CI pipeline, load testing |

---

## 4. Relational Database Schema (`15` Tables, Head `834461ffc6ef`)

Verified directly against [`backend/models/__init__.py`](file:///c:/Users/hp/voice-ai-platform/backend/models/__init__.py) and SQLAlchemy metadata:

1. **`users`** (`id`, `email`, `display_name`, `password_hash`, `is_active`, `is_admin`, `created_at`, `updated_at`) — tenant root.
2. **`api_keys`** (`user_id -> users.id CASCADE`, `key_prefix`, `key_digest`, `scopes`, `is_active`, `last_used_at`, `expires_at`, `revoked_at`).
3. **`refresh_tokens`** (`user_id -> users.id CASCADE`, `token_digest`, `family_id`, `replaced_by_id`, `expires_at`, `revoked_at`) — replay-revoked token families.
4. **`agents`** (`owner_id -> users.id RESTRICT`, `nullable=True` for legacy pre-4.8 rows; persona/LLM/STT/TTS/profile/vocabulary_hints; `rag_enabled`, `retrieval_top_k`, `retrieval_min_similarity`, `rag_context_token_budget`, `knowledge_response_policy`; `tools_enabled`, `max_tool_calls_per_turn`, `tool_execution_policy`; `is_active`).
5. **`sessions`** (`agent_id -> agents.id RESTRICT`, `status`, `started_at`, `ended_at`, plus **19 `snapshot_*` columns** freezing agent config at session start).
6. **`messages`** (`session_id -> sessions.id CASCADE`, `sequence_number`, `role`, `content`, `sources_json`, `created_at`) — deterministic turn ordering even within identical timestamps.
7. **`knowledge_bases`** (`owner_id -> users.id RESTRICT`, `name`, `description`, `is_active`).
8. **`agent_knowledge_bases`** (`agent_id -> agents.id CASCADE`, `knowledge_base_id -> knowledge_bases.id CASCADE`).
9. **`documents`** (`knowledge_base_id -> knowledge_bases.id CASCADE`, `storage_key`, `file_type`, `file_size`, `sha256_hash`, `status`, `processing_error`, `page_count`, `character_count`, `chunk_count`, `embedded_chunk_count`, `ingestion_version`, `processed_at`).
10. **`document_chunks`** (`document_id -> documents.id CASCADE`, `chunk_index`, `chunk_text`, `token_count`, `character_count`, `page_start`, `page_end`, `section_heading`, `content_hash`).
11. **`document_embeddings`** (`chunk_id -> document_chunks.id CASCADE`, `embedding_model`, `model_revision`, `embedding_dimension`, `vector_blob`, `vector_format`, `is_normalized`, `preprocessing_config`).
12. **`tool_credentials`** (`owner_id -> users.id RESTRICT`, `name`, `credential_type`, `header_name`, `encrypted_secret`, `key_version`, `secret_mask`, `is_active`, `last_rotated_at`, `revoked_at`).
13. **`tools`** (`owner_id -> users.id RESTRICT`, `credential_id -> tool_credentials.id SET NULL`, `name`, `tool_type`, `parameters_schema_json`, `execution_config_json`, `risk_classification`, `requires_confirmation`, `timeout_seconds`, `is_active`).
14. **`agent_tools`** (`agent_id -> agents.id CASCADE`, `tool_id -> tools.id CASCADE`).
15. **`tool_executions`** (`owner_id -> users.id RESTRICT`, `agent_id -> agents.id RESTRICT`, `session_id -> sessions.id SET NULL`, `tool_id -> tools.id SET NULL`, `tool_name`, `tool_call_id`, `turn_id`, `arguments_json`, `arguments_hash`, `status`, `confirmation_status`, `confirmation_summary`, `confirmation_expires_at`, `confirmed_by_user_id`, `confirmed_at`, `idempotency_key`, `result_json`, `error_message`, `execution_duration_seconds`).

---

## 5. Complete API Surface (`72` OpenAPI Operations + Playground + WebSocket)

Verified live from `app.openapi()["paths"]`, [`backend/main.py`](file:///c:/Users/hp/voice-ai-platform/backend/main.py), and [`backend/routes/websocket.py`](file:///c:/Users/hp/voice-ai-platform/backend/routes/websocket.py):

- **Root & UI (unlisted in OpenAPI for UI):** `GET /` (public), `GET /docs`, `GET /redoc`, `GET /openapi.json`, `GET /playground`, `MOUNT /playground/static`.
- **Health & Metrics:** `GET /api/v1/health` (public liveness), `GET /api/v1/health/ready` (`Bearer/APIKey`), `GET /api/v1/health/models` (`Bearer/APIKey`), `GET /api/v1/metrics` (`Bearer/APIKey`).
- **Authentication & API Keys:**
  - Public auth routes: `POST /api/v1/auth/register`, `/login`, `/refresh`, `/logout`.
  - **JWT-only** (`BearerAuth`, rejects API keys): `GET /api/v1/auth/me`, `GET/POST /api/v1/api-keys`, `GET/DELETE /api/v1/api-keys/{key_id}`, `GET/POST /api/v1/credentials`, `GET/PATCH/DELETE /api/v1/credentials/{credential_id}`.
- **Models & Profiles:** `GET /api/v1/models`, `POST /api/v1/models/warmup`, `POST /api/v1/models/embeddings/warmup`.
- **Agents & Bindings:** `GET/POST /api/v1/agents`, `GET/PATCH/DELETE /api/v1/agents/{agent_id}`, `GET/POST /api/v1/agents/{agent_id}/knowledge-bases`, `DELETE /api/v1/agents/{agent_id}/knowledge-bases/{knowledge_base_id}`, `GET/POST /api/v1/agents/{agent_id}/tools`, `DELETE /api/v1/agents/{agent_id}/tools/{tool_id}`.
- **Knowledge Bases, Documents & Retrieval:** `GET/POST /api/v1/knowledge-bases`, `GET/PATCH/DELETE /api/v1/knowledge-bases/{knowledge_base_id}`, `GET/POST /api/v1/knowledge-bases/{knowledge_base_id}/documents`, `GET/DELETE /api/v1/documents/{document_id}`, `GET /api/v1/documents/{document_id}/status`, `GET /api/v1/documents/{document_id}/chunks`, `POST /api/v1/documents/{document_id}/process`, `POST /api/v1/knowledge-bases/{knowledge_base_id}/search`, `POST /api/v1/agents/{agent_id}/knowledge/search`.
- **Tools & Confirmations:** `GET /api/v1/tools/builtins`, `GET/POST /api/v1/tools`, `GET/PATCH/DELETE /api/v1/tools/{tool_id}`, `GET /api/v1/tool-executions`, `GET /api/v1/tool-executions/{execution_id}`, `POST /api/v1/tool-executions/{execution_id}/confirm`, `POST /api/v1/tool-executions/{execution_id}/reject`.
- **Sessions & Inference:**
  - Stateless: `POST /api/v1/stt`, `POST /api/v1/tts`, `POST /api/v1/chat`, `POST /api/v1/chat/stream` (SSE), `POST /api/v1/voice` (WAV output).
  - Stateful: `GET/POST /api/v1/sessions`, `GET /api/v1/sessions/{session_id}`, `POST /api/v1/sessions/{session_id}/end`, `GET /api/v1/sessions/{session_id}/messages`, `GET /api/v1/sessions/{session_id}/tool-executions`, `POST /api/v1/sessions/{session_id}/chat`, `POST /api/v1/sessions/{session_id}/chat/stream` (SSE), `POST /api/v1/sessions/{session_id}/voice`, `POST /api/v1/sessions/{session_id}/token` (mints single-use WS ticket).
  - WebSocket: `WS /ws/voice/{session_id}` (ticket-authenticated first frame).

---

## 6. Feature-by-Feature Implementation Audit Summary

| Feature Domain | Implementation Status | Core Modules | Automated Test Coverage | Verified Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Auth, JWT, API Keys, Refresh Rotation & Ownership** | **Complete** | `security.py`, `dependencies.py`, `auth_service.py`, `api_key_service.py`, `auth.py`, `api_keys.py`, `cli.py` | `test_auth.py`, `test_authorization.py` | In-memory WS ticket store (`VoiceTicketManager`); requires `--workers 1`; pre-4.8 agents (`owner_id=NULL`) hidden until assigned via `backend.cli assign-legacy-agents` |
| **Agent Config & Model Profiles** | **Complete** | `profiles.py`, `agent_service.py`, `agents.py`, `models.py` | `test_agents.py`, `test_profiles_and_onnx.py` | `custom` profile cannot skip `high_accuracy` restriction cleanly when English-only STT (`base.en`) + non-`en` language is paired (blocked intentionally) |
| **Model Lifecycle & Bounded Concurrency** | **Complete** | `model_manager.py` | `test_model_manager.py` | `MAX_CONCURRENT_INFERENCE=1` (prevents OOM on 4 GB VRAM); single active STT/TTS slot reloads cleanly on model switch |
| **Stateless & Stateful Chat + SSE Streaming** | **Complete** | `context_manager.py`, `conversation_service.py`, `chat.py`, `sessions.py` | `test_context_manager.py`, `test_conversation.py`, `test_sessions.py`, `test_inference.py` | Context token estimation uses char heuristic (`chars / 3.5`), not exact Qwen3 BPE tokenizer |
| **Real-Time Voice Streaming (`WS /ws/voice/{id}`)** | **Complete (Half-Duplex)** | `websocket.py`, `realtime_voice_service.py`, `audio_buffer.py`, `engine/vad.py`, `engine/stt.py`, `engine/tts_onnx.py`, `engine/text_buffer.py`, `engine/voice_normalization.py` | `test_websocket.py`, `test_realtime_voice.py`, `test_phase58_hardening.py`, `test_phase59_voice_normalization.py` | **Half-duplex only** (no barge-in/AEC); `base.en` mis-hears hyphenated IDs like `NR-1001` as `NR-101` in synthetic voice test without domain hotwords |
| **Knowledge Base, Ingestion & BGE Embeddings** | **Complete** | `knowledge_base_service.py`, `storage_service.py`, `document_service.py`, `text_extractor.py`, `text_chunker.py`, `embedding_service.py`, `document_processor.py`, `ingestion_manager.py` | `test_knowledge_bases.py`, `test_documents.py`, `test_document_processing.py`, `test_text_chunker.py`, `test_embeddings.py`, `test_ingestion_pipeline.py` | **Scanned/image PDFs rejected** (`ScannedPDFError`, no OCR); CPU single-worker queue yields to active voice turns |
| **Semantic Retrieval & Hybrid RAG** | **Complete** | `vector_search_service.py`, `retrieval_service.py`, `retrieval_policy.py`, `rag_context_builder.py`, `rag_service.py`, `knowledge_cache.py` | `test_vector_search.py`, `test_retrieval.py`, `test_rag.py`, `test_rag_context.py`, `test_rag_voice_integration.py` | English-only embedding (`BAAI/bge-small-en-v1.5`); exact vector search capped at `25,000` chunks |
| **Native Tool Calling, Fernet Vault, SSRF & Confirmations** | **Complete (with `1.7B` LLM limits)** | `engine/tool_calling.py`, `tool_registry.py`, `tool_service.py`, `tool_executor.py`, `tool_confirmation_service.py`, `http_tool_service.py`, `credential_service.py`, `agent_orchestrator.py` | `test_tools.py`, `test_tool_calling.py`, `test_tool_execution.py`, `test_tool_authorization.py`, `test_http_tools.py`, `test_agent_orchestrator.py`, `test_phase59_orchestration.py`, `test_phase59_confirmation.py` | `qwen3:1.7b` still occasionally drops secondary tool calls in noisy multi-turn RAG+tool chains (`s7_rag_plus_tool`, `d41_mt_calc_after_kb`, `d45_rag_plus_order`) |
| **Browser Playground (`/playground`)** | **Complete as Dev Tool (No Tenant UI)** | `frontend/playground/*` | `test_browser_playground_and_static_assets_served` (static serving only; no Playwright E2E) | Developer playground only: cannot manage KBs/Tools CRUD directly (requires Swagger `/docs` or REST); live DOM/mic interactions unverified by headless browser test |
| **CI / Deployment Packaging** | **Partial (CI only)** | `.github/workflows/ci.yml`, `requirements.txt`, `.env.example` | `test_phase59_config_consistency.py` | **No `Dockerfile` / `docker-compose.yml`**; remote GitHub Actions CI run **UNVERIFIED** locally |
