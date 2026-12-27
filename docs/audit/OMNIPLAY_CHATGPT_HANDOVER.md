# MASTER PROJECT CONTEXT FOR CHATGPT — OMNIPLAY OPEN VOICE AI PLATFORM

> **Instructions for Receiving AI Assistant (Project Architect & Engineering Mentor):**
> You are taking over technical mentorship and architectural guidance for **OmniPlay – Open Voice AI Platform** (`c:\Users\hp\voice-ai-platform`, GitHub remote `https://github.com/devlopingandroid/OmniPlay.git`). Every detail in this document comes from a verified, read-only codebase audit conducted on **2026-12-25** at Git commit **`52c10e5`** (branch `main`). Treat every database column, API route, security invariant, benchmark number, and known gap below as ground truth. Never assume Phase 6 features exist yet, never weaken existing authentication/SSRF/confirmation gates, and always verify hardware limits (`i5-12500H`, `16 GB RAM`, `RTX 3050 4 GB VRAM`, Windows, Python `3.12.7`) before recommending heavier models or multi-worker deployment.

---

## 1. Executive Identity, Vision, and Current Boundary

**OmniPlay** (`APP_NAME = "Voice AI Platform"`, `APP_VERSION = "0.1.0"`) is a **self-hosted, local-first, open-source Voice AI Agent Platform** inspired by commercial SaaS offerings such as **OmniDimension**, **Vapi**, and **Retell AI**. Its core mission is to give developers, startups, and privacy-sensitive teams a complete, programmable, zero-mandatory-API-cost voice agent stack that runs locally on consumer hardware while offering multi-tenant ownership, configurable agent personas, stateful session persistence, document knowledge bases (RAG), and permissioned tool calling.

Unlike toy CLI voice assistants, OmniPlay separates:
1. **`engine/` (2,363 LOC across 10 files):** Reusable local inference wrappers (Silero VAD, Faster Whisper STT, Kokoro ONNX + PyTorch TTS, Ollama `LLMProvider`, `SentenceBuffer`, `EmbeddingProvider`, and native Ollama Draft-2020-12 `tool_calling.py`).
2. **`backend/` (21,628 LOC across 86 files):** A production-structured FastAPI modular monolith with SQLite + SQLAlchemy 2.x + Alembic, Argon2id/JWT/API-key auth, rate limiting, metrics, bounded background document ingestion, exact NumPy vector search, SSRF-hardened external HTTP/webhook tooling, and single-use human confirmation gates.
3. **`frontend/playground/` (2,496 LOC across 4 files):** A vanilla ES6 HTML/CSS/JS developer testing console powered by an `AudioWorklet` (`48 kHz -> 16 kHz PCM16`) and Web Audio API (`24 kHz PCM16`) served from `GET /playground`.
4. **`experiments/` (3,760 LOC across 18 files) & `load_tests/` (114 LOC):** Offline CLI prototypes, Northstar Robotics synthetic mock server (`experiments/northstar_mock_api.py`), reproducible benchmark runner (`experiments/phase58_benchmark.py`), and Locust REST load suite (`load_tests/locustfile.py`).
5. **`tests/` (10,427 LOC across 33 files):** 31 `test_*.py` modules containing **129 automated tests** verifying every subsystem with isolated `tmp_path` SQLite DBs and deterministic mocks.

**Current Scope Boundary:** Phases **1 through 5.8** are implemented in backend/engine/playground code and benchmarked locally. **Phase 6** (React/Next.js dashboard, Docker/PostgreSQL/Redis horizontal scaling, external telephony/SIP/WebRTC trunks, distributed queues) has **NOT** started.

---

## 2. Reconstructed Development History & Verification of Prior State

The repository contains **39 Git commits** spanning `2026-12-11` to `2026-12-24` across three branches (`main` at `52c10e5` `[origin/main]`, plus historical merged feature branches `feature/backend` at `29f034a` and `feature/voice-agent` at `a85e542`):

| Phase | Commit Range / Dates | Milestone Summary | Verification State |
| :--- | :--- | :--- | :--- |
| **Phase 1–3** | `7cffa24` .. `9101fc8` (2026-12-11) | Local CLI STT/LLM/TTS/VAD experiments; extracted reusable `engine/` providers and multi-threaded `streaming_assistant.py`. | **Complete** |
| **Phase 4.1–4.4** | `f62386d` .. `2aa9932` (2026-12-12) | FastAPI app factory, Pydantic `Settings`, SQLite/Alembic initial schema (`ec72d260c02b`), Agents CRUD, `ModelManager`, REST `/stt`, `/tts`, `/chat`, `/chat/stream` (SSE), `/voice`. | **Complete** |
| **Phase 4.5–4.7** | `97ed19e` (2026-12-12) | Immutable `sessions.snapshot_*` config & `sequence_number` (`f1abeb96c594`), `ContextManager`, `/sessions/*` + `SessionLockManager`, `WS /ws/voice/{session_id}`, `StreamingAudioBuffer`, Browser Playground. | **Complete** |
| **Phase 4.8–4.9a** | `0ed120c` (2026-12-12) | `users`, `api_keys`, `refresh_tokens`, `agents.owner_id` (`66a32a013e1d`), Argon2id (`pwdlib`), JWT + Swagger dual security schemes, single-use WS tickets, rate limiter, metrics, Locust, CI. | **Complete** |
| **Phase 4.9b & Phase 4 Completion** | `155dfc7`, `240833d` (2026-12-12) | Latency regression diagnosis (CPU thread oversubscription fixed), Kokoro ONNX integration (`ONNXTTSProvider`), `fast` / `balanced` / `high_accuracy` profiles (`cae679a99cf2`), `vocabulary_hints`, hallucination filter, assistant identity boundary. | **Complete** |
| **Phase 5.1–5.8** | `4a60c43` (2026-12-14) | Knowledge Bases & documents (`dac029e7956b`), chunks & 384-d `float32_le` embeddings (`d8eab9ef88af`), agent RAG policies & `messages.sources_json` (`68fd4aaadc0f`), native tools + encrypted credentials + SSRF HTTP/Webhooks + single-use confirmations (`834461ffc6ef`), Northstar mock QA, and Phase 5.8 optimizations (`STT_DEVICE="auto"`, ONNX `intra_op=4` + sentence splitting, `SentenceBuffer` tuning, hybrid lexical retrieval, recursive secret redaction, `turn_id` metrics). | **Complete (with noted Qwen 1.7B live caveats)** |
| **Post-5.8 Maintenance** | `62cf991` .. `52c10e5` (2026-12-15 to 2026-12-24) | Five commits solely editing `README.md` (`62cf991`, `296ba0b`, `e76b774`, `52c10e5`) and fixing Ruff lint warnings inside `experiments/phase58_benchmark.py` and `experiments/test_tts.py` (`0cbfa8b`). **Zero application code changes after `4a60c43`.** | **Complete (HEAD `52c10e5`)** |

**Repository Totals (excluding `.git`, `.venv`, `data`, `models`, caches, `*.db`, `*.wav`):** **172 files**, **43,079 lines** (`157` Python files = `39,166` lines; `2` JS files = `1,707` lines; `1` CSS = `508` lines; `1` HTML = `281` lines). Zero `TODO`/`FIXME`/`XXX` markers exist across source files.

---

## 3. Verified Technology Stack & Installed Environment

Verified inside `.\.venv\Scripts\python.exe` on `2026-12-24/25`:
- **Python & System:** `Python 3.12.7` (MSC v.1941 64-bit, Windows), `pip check` -> `No broken requirements found.`, `ruff check backend engine alembic tests load_tests experiments` -> `All checks passed!`, `alembic current` -> `834461ffc6ef (head)`, `pytest tests -v` -> **`129 passed in 85.10s`** (mocked providers, isolated temp DBs).
- **GPU & Ollama:** `NVIDIA GeForce RTX 3050 Laptop GPU` (driver `610.91`, `4096 MiB` total VRAM); local Ollama model `qwen3:1.7b` (`8f68893c685c`, `1.4 GB` size).
- **Key Packages (`requirements.txt` frozen list):**
  - Web/DB: `fastapi==0.167.0`, `uvicorn`, `pydantic-settings`, `SQLAlchemy==2.1.10`, `alembic==1.20.1`, `httpx`, `httpcore`, `certifi`, `python-multipart`.
  - Security: `PyJWT==2.15.1`, `pwdlib==0.4.2`, `argon2-cffi==25.1.0`, `cryptography==51.0.1` (`MultiFernet`).
  - Speech/Audio: `faster-whisper==1.2.1`, `ctranslate2==4.9.2`, `kokoro-onnx==0.6.1`, `onnxruntime==1.32.0`, `kokoro==0.9.4`, `torch==2.15.0`, `silero-vad==6.3`, `numpy`, `soundfile`, `scipy`.
  - RAG/Docs/Tools: `sentence-transformers==6.3.0`, `transformers==5.27.0`, `pypdf==7.3.1`, `jsonschema==4.26.0`.
  - QA/Tooling: `pytest==9.2.0`, `ruff==0.17.7`, `locust==2.48.0`.
- **On-Disk Model Binaries (`models/kokoro-onnx/`, gitignored):**
  - `kokoro-v1.0.onnx` (`325,532,387` bytes) & `voices-v1.0.bin` (`28,214,398` bytes).
  - `BAAI/bge-small-en-v1.5` (`~133 MB` safetensors cached under HF hub cache).

---

## 4. Complete Database Architecture (SQLite + 15 ORM Tables + 8 Alembic Revisions)

`backend/core/database.py` configures synchronous SQLAlchemy 2.x against SQLite (`DATABASE_URL="sqlite:///./voiceai.db"`) with `check_same_thread=False` and `PRAGMA foreign_keys=ON`. Every table uses `CHAR(32)` UUID primary keys and UTC datetimes (`utc_now`), with constraint naming conventions in `backend/models/base.py` and `render_as_batch=True` in `alembic/env.py`.

### 4.1 Complete Table Reference
1. **`users`:** `id`, unique `email`, `display_name`, Argon2id `password_hash`, `is_active`, `is_admin`, timestamps.
2. **`api_keys`:** `id`, `user_id` (`CASCADE`), `name`, `key_prefix`, unique SHA-256 `key_digest`, JSON `scopes`, `is_active`, `created_at`, `last_used_at`, `expires_at`, `revoked_at`.
3. **`refresh_tokens`:** `id`, `user_id` (`CASCADE`), unique SHA-256 `token_digest`, `family_id`, `replaced_by_id`, `expires_at`, `created_at`, `revoked_at`.
4. **`agents`:** `id`, nullable `owner_id` (`RESTRICT` -> `users.id`), `name`, `description`, `system_prompt`, `llm_model`, `stt_model`, `stt_beam_size` (`1..5`), `tts_model`, `tts_runtime` (`onnx|pytorch`), `model_profile` (`fast|balanced|high_accuracy|custom`), `voice`, `vocabulary_hints`, `language`, `temperature` (`0..2`), `max_tokens` (`1..4096`), `rag_enabled`, `retrieval_top_k` (`1..10`), `retrieval_min_similarity` (`0..1`), `rag_context_token_budget` (`100..1500`), `knowledge_response_policy` (`knowledge_only|hybrid`), `tools_enabled`, `max_tool_calls_per_turn` (`1..5`), `tool_execution_policy` (`confirm_side_effects|confirm_all|read_only_only`), `is_active`, timestamps.
5. **`sessions`:** `id`, `agent_id` (`RESTRICT`), `status` (`active|completed|failed|cancelled`), `started_at`, `ended_at`, plus **19 immutable `snapshot_*` columns** capturing the agent's prompt, model profile, STT/TTS/LLM configs, vocabulary hints, RAG config, and Tool config at session creation.
6. **`messages`:** `id`, `session_id` (`CASCADE`), `sequence_number`, `role` (`user|assistant|system`), `content`, `sources_json` (compact RAG provenance), `created_at`. Deterministic ordering uses `(session_id, sequence_number ASC, created_at ASC)`.
7. **`knowledge_bases`:** `id`, `owner_id` (`RESTRICT`), `name`, `description`, `is_active`, timestamps.
8. **`agent_knowledge_bases`:** `id`, `agent_id` (`CASCADE`), `knowledge_base_id` (`CASCADE`), `created_at`, unique `(agent_id, knowledge_base_id)`.
9. **`documents`:** `id`, `knowledge_base_id` (`CASCADE`), `original_filename`, unique `storage_key`, `file_type` (`pdf|txt|markdown`), `file_size`, `sha256_hash` (unique per KB), `status` (`uploaded|queued|processing|embedding|ready|failed`), `processing_error`, `page_count`, `character_count`, `chunk_count`, `embedded_chunk_count`, `ingestion_version`, timestamps, `processed_at`.
10. **`document_chunks`:** `id`, `document_id` (`CASCADE`), `chunk_index` (unique per doc), `chunk_text`, `token_count`, `character_count`, `page_start`, `page_end`, `section_heading`, `content_hash`, `created_at`.
11. **`document_embeddings`:** `id`, `chunk_id` (`CASCADE`), `embedding_model`, `model_revision`, `embedding_dimension`, `vector_blob` (`BLOB`, enforced `length(vector_blob) = embedding_dimension * 4`, i.e., `1536` bytes for 384-d `float32_le`), `vector_format`, `is_normalized`, `preprocessing_config`, `created_at`, unique `(chunk_id, embedding_model, model_revision)`.
12. **`tool_credentials`:** `id`, `owner_id` (`RESTRICT`), `name` (unique per owner), `credential_type` (`bearer|api_key|basic`), `header_name`, `MultiFernet` `encrypted_secret`, `key_version`, `secret_mask` (`****1234`), `is_active`, `last_rotated_at`, `revoked_at`, timestamps.
13. **`tools`:** `id`, `owner_id` (`RESTRICT`), `name` (unique per owner, `[a-z][a-z0-9_]{1,63}`), `display_name`, `description`, `tool_type` (`builtin|http|webhook`), `parameters_schema_json`, `execution_config_json`, `credential_id` (`SET NULL` -> `tool_credentials.id`), `risk_classification` (`read_only|side_effect`), `requires_confirmation`, `timeout_seconds` (`0.5..30.0`), `is_active`, timestamps.
14. **`agent_tools`:** `id`, `agent_id` (`CASCADE`), `tool_id` (`CASCADE`), `created_at`, unique `(agent_id, tool_id)`.
15. **`tool_executions`:** `id`, `owner_id` (`RESTRICT`), `agent_id` (`RESTRICT`), `session_id` (`SET NULL`), `tool_id` (`SET NULL`), `tool_name`, `tool_call_id`, `turn_id`, `arguments_json`, canonical SHA-256 `arguments_hash`, `status` (`requested|validating|awaiting_confirmation|approved|executing|succeeded|failed|rejected|cancelled|expired|unknown_outcome`), `confirmation_status` (`not_required|pending|confirmed|rejected|expired|cancelled`), `confirmation_summary`, `confirmation_expires_at`, `confirmed_by_user_id`, `confirmed_at`, `idempotency_key`, `result_json`, sanitized `error_message`, `execution_duration_seconds`, timestamps.

### 4.2 Alembic Revisions (Linear Chain)
`ec72d260c02b` (core) -> `f1abeb96c594` (snapshots/seq) -> `66a32a013e1d` (users/keys/refresh/owner) -> `cae679a99cf2` (profiles/onnx/vocab) -> `dac029e7956b` (KBs/docs) -> `d8eab9ef88af` (chunks/embeddings) -> `68fd4aaadc0f` (RAG/sources) -> `834461ffc6ef` (tools/credentials/executions — current `head`).

---

## 5. Complete API, Security, and Protocol Inventory

The application registers **74 routes** (`73 HTTP` across `main.py` + `18` router modules, plus `1 WebSocket` route; `53` unique OpenAPI paths).

### 5.1 Authentication & Security Controls
- **Startup Guard:** `validate_auth_settings()` aborts boot if `JWT_SECRET_KEY` is missing, `<32` chars, or matches insecure placeholders.
- **3 Credential Types:**
  1. **`BearerAuth` JWT (`Authorization: Bearer <token>`):** 15-min access JWTs (`HS256`, strict `iss`/`aud`/`exp`/`type="access"` check) paired with Argon2id password verification (`pwdlib`) and 7-day `HttpOnly` refresh cookies (`refresh_tokens`) with family revocation on reuse replay.
  2. **`DeveloperAPIKey` (`X-API-Key: omni_...` or `Authorization: ApiKey omni_...`):** 10 supported scopes (`agents:read`, `agents:write`, `sessions:read`, `sessions:write`, `inference:execute`, `knowledge:read`, `knowledge:write`, `tools:read`, `tools:write`, `tools:execute`). Precedence: `Authorization` header takes precedence over `X-API-Key`. API keys return `403` on `/auth/me`, `/api-keys*`, and `/credentials*`.
  3. **Single-Use WS Tickets (`VoiceTicketManager`):** `POST /api/v1/sessions/{id}/token` issues a 60s in-memory ticket bound to `(user_id, session_id, agent_id)`, consumed once via `{"type": "auth", "ticket": "..."}` within `5.0s` of WS accept.
- **Tenant Isolation:** All queries scope strictly to `principal.user_id`; cross-tenant UUID lookups return `404` rather than `403` to prevent ID enumeration. Legacy agents with `owner_id IS NULL` must be claimed via `python -m backend.cli assign-legacy-agents --user-id <UUID>`.
- **Rate Limits & Edge Hardening:** Sliding-window LRU (max 10,000 buckets): login `10/min`, register `5/min`, REST `120/min`, inference `30/min`, WS handshakes `20/min`, concurrent WS sessions `4`, WS binary audio frames `80/sec`. Headers inject `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and strict `CORS_ALLOWED_ORIGINS`. `X-Forwarded-For` is ignored unless `TRUST_PROXY_HEADERS=true`. Sanitized error envelopes never expose tracebacks, DB paths, or secrets.

### 5.2 Endpoint Map by Router
- **Root/UI/Health/Metrics/Models:** `GET /`, `GET /playground`, `GET /api/v1/health`, `GET /api/v1/health/ready`, `GET /api/v1/health/models`, `GET /api/v1/metrics`, `GET /api/v1/models`, `POST /api/v1/models/warmup`, `POST /api/v1/models/embeddings/warmup`.
- **Auth & Keys:** `POST /auth/register` (`403` while `PUBLIC_REGISTRATION_ENABLED=false`), `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me`, `POST/GET /api-keys`, `GET/DELETE /api-keys/{key_id}`.
- **Agents & Sessions:** CRUD `/agents`, `/sessions`, `/sessions/{id}/messages`, `/sessions/{id}/end`, `/sessions/{id}/token`, stateful `/sessions/{id}/chat`, `/chat/stream`, `/voice`.
- **Stateless Inference:** `POST /stt`, `POST /tts`, `POST /chat`, `POST /chat/stream` (SSE), `POST /voice`.
- **Knowledge Bases, Docs & Retrieval:** CRUD `/knowledge-bases`, `/agents/{id}/knowledge-bases`, `/knowledge-bases/{kb_id}/documents`, `/documents/{doc_id}` (`/status`, `/process`, `/chunks`), `POST /knowledge-bases/{kb_id}/search`, `POST /agents/{id}/knowledge/search`.
- **Tools, Credentials & Confirmations:** `GET /tools/builtins`, CRUD `/tools`, `/agents/{id}/tools`, CRUD `/credentials` (JWT only), `GET /tool-executions`, `GET /sessions/{id}/tool-executions`, `GET /tool-executions/{id}`, `POST /tool-executions/{id}/confirm`, `POST /tool-executions/{id}/reject`.
- **Real-Time Voice WS (`WS /ws/voice/{session_id}`):**
  - Input binary: `16,000 Hz`, mono, `pcm_s16le` (`<= 65,536` bytes/frame).
  - Output binary: `24,000 Hz`, mono, `pcm_s16le` emitted between `audio_start` and `audio_end`.
  - Client JSON control events: `auth`, `start`, `stop`, `playback_done` (accepts optional `turn_id`), `ping`, `end_session`.
  - Server JSON events: `ready`, `listening`, `speech_started`, `speech_ended`, `transcribing`, `transcript`, `retrieval_started`, `retrieval_completed`, `knowledge_sources`, `thinking`, `tool_call_requested`, `tool_validation_completed`, `tool_confirmation_required`, `tool_execution_started`, `tool_execution_completed`, `tool_execution_failed`, `tool_execution_cancelled`, `assistant_text_delta`, `llm_done`, `audio_start`, `audio_first_sent`, `audio_end`, `turn_completed`, `pong`, `error`, `session_ended`.

---

## 6. Deep Dive: Subsystems & Engineering Invariants

### 6.1 ModelManager & Thread Contention Controls (`backend/main.py` & `model_manager.py`)
`main.py` pins OpenMP/MKL before model loads (`OMP_WAIT_POLICY=PASSIVE`, `KMP_BLOCKTIME=0`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `torch.set_num_interop_threads(1)`) to eliminate CTranslate2/ONNX/PyTorch CPU oversubscription that caused an earlier `19.43s` Phase 4.9 regression. `ModelManager` uses lazy/optional single-slot instance reuse (`_stt_lock`, `_tts_lock`, `_llm_lock`, `_vad_lock`, `_embedding_lock`), strict `BoundedSemaphore(MAX_CONCURRENT_INFERENCE=1)`, and a bounded `ThreadPoolExecutor(max_workers=2)` so synchronous AI work never blocks the FastAPI asyncio event loop.

### 6.2 Three Configurable Profiles (`backend/core/profiles.py`)
1. **`fast` (Default for new English agents):** Faster Whisper `base.en` (`beam=1`, `int8`/CUDA `auto`) + `qwen3:1.7b` (`think=false`, `ctx=2048`) + `kokoro-onnx` (`CPUExecutionProvider`, `intra_op=4`). Rejects non-English languages (`422`).
2. **`balanced`:** `base.en` (`beam=1`) + `qwen3:1.7b` + PyTorch `kokoro` fallback (`CPU`).
3. **`high_accuracy`:** Multilingual `small` (`beam=3`) + `qwen3:1.7b` + `kokoro-onnx`. Supports 10 STT languages (`en, es, fr, de, it, pt, hi, ja, ko, zh`), explicitly reporting `tts_hindi_supported=False` because Kokoro-82M lacks complete Hindi synthesis.
- Agents also support `vocabulary_hints` (`<= 240` chars) passed to Faster Whisper `hotwords` and conservative hallucination rejection (`is_hallucinated_transcript` + ultra-low energy check).

### 6.3 Streaming Voice Overlap & SentenceBuffer
To avoid waiting for full LLM completion or large audio buffers, `realtime_voice_service.py` pairs `SentenceBuffer(min_chars=6, max_chars=110, first_chunk_max_chars=60)` with `ONNXTTSProvider.stream_pcm` (sentence splitting that merges tiny `<12`-char fragments). LLM token streaming and Kokoro TTS synthesis run concurrently across two worker threads connected by a bounded queue and serialized outgoing WS queue (`depth=32`).

### 6.4 RAG Ingestion, Retrieval & Security Boundaries
- **Ingestion (`IngestionManager`):** Daemon thread (`max_concurrent=1`, `queue_max=32`) checks `ModelManager` voice-active state and yields between 16-chunk CPU embedding batches. Interrupted `queued/processing/embedding` docs recover cleanly to `failed` on app restart. Scans/encrypted PDFs and non-UTF8 files fail cleanly without saving chunks.
- **Chunking & Vectors:** `TextChunker` uses HuggingFace BGE WordPiece (`target=256`, `overlap=32`, `max=450` tokens). `EmbeddingProvider` generates 384-d unit-normalized vectors (`float32_le` SQLite BLOBs).
- **Search (`VectorSearchService` & `KnowledgeCache`):** Pre-filters strictly in SQL (`owner_id`, `KB.is_active`, `doc.status='ready'`), embeds query with instruction prefix + 128-entry query cache, searches 32 MB LRU matrix cache (or batched 2k scans up to `25,000` chunks) with cosine dot product + lexical exact-term boost (`threshold=0.45` default). Incompatible embedding revisions return `409`.
- **Context Safety (`rag_context_builder.py`):** Delimits chunks inside `[UNTRUSTED_KNOWLEDGE_EVIDENCE]...[/UNTRUSTED_KNOWLEDGE_EVIDENCE]` capped to `rag_context_token_budget` (`700` Qwen tokens via `ceil(chars/3.2)+8`). Enforces `knowledge_only` vs `hybrid` policy, and prepends `apply_assistant_identity_boundary()` so Ava never claims to be the user or invents unknown user names.

### 6.5 Tool Calling, Builtins, Credentials, SSRF & Confirmation
- **Schema Validation (`engine/tool_calling.py`):** Enforces Draft-2020-12 JSON Schema, `additionalProperties=false`, max 16 KB, max nesting depth 6, zero `$ref`/`$dynamicRef`, canonical SHA-256 `arguments_hash`, schema-guided numeric coercion, and unit alias normalization. Prohibits `eval`/`exec`/shell/DB-stored code (`422`).
- **Built-in Registry (`tool_registry.py`):** `get_current_datetime`, `calculate` (AST-evaluated max 32 nodes), `convert_units`, `search_knowledge_base` (agent-KB scoped), `demo_check_appointment_slots`.
- **Credentials (`credential_service.py`):** `MultiFernet` with key-version tracking and rotation support; **fails closed (`503`)** if `CREDENTIAL_ENCRYPTION_KEY` is blank or equals `JWT_SECRET_KEY`.
- **SSRF Pinning (`http_tool_service.py`):** Enforces HTTPS & port `[443]` & host allowlists by default (local dev testing requires explicit `HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS`), resolves DNS upfront and pins validated IPs onto `httpcore.SyncBackend` (`_PinnedIPNetworkBackend`), blocks loopback/private/link-local/`169.254.169.254` IPs, disables redirects & proxy env vars (`trust_env=false`), bounds response bytes (`262,144`), signs webhooks (`X-OmniPlay-Signature-256`), strips secret keys recursively (`auth`, `token`, `secret`, `password`, `api_key`), and logs ambiguous side-effect timeouts as `unknown_outcome`.
- **Orchestration & Confirmation:** Bounded to `max_rounds=2`, `max_calls_per_turn=3`, deduplicating repeated calls. Decision rounds run with `stream=false` so raw tool JSON isn't spoken by Kokoro. Side-effects pause in `awaiting_confirmation` (`TTL=300s`); `/confirm` executes an atomic single-use conditional DB update checking hash, TTL, ownership, and live permissions.

---

## 7. Measured Performance & Quality Ground Truth (No Extrapolations)

All metrics recorded on `Intel Core i5-12500H`, `16 GB RAM`, `RTX 3050 4 GB VRAM`, Windows:
1. **End-to-End WebSocket Voice (`ws_e2e_final.json`, 5 warm turns, Fast Profile):**
   - Speech-end -> 1st audio sent: **`2.9653s`** (improved from `5.5412s` / `19.43s` historical)
   - STT median: **`1.3301s`** | LLM TTFT: **`0.0588s`** | LLM Total: **`0.5687s`** | Sentence Buffer: **`0.0157s`** | TTS 1st Chunk: **`1.5329s`** | Zero negative metrics.
   - Controlled Fast Profile `phase58_eval_results.json` (plugged 90% battery): Cond A (No RAG/Tools) **`2.7080s`** (`p95 2.7491s`), Cond B (RAG only) **`2.9920s`** (`p95 3.2570s`), Cond D (RAG + `search_knowledge_base`) **`3.8530s`** (`p95 3.8880s`). Warmup took `10.282s`; RSS reached `1194.8 MB`.
2. **STT Sweep (`step2_stt_sweep.json`, 11-clip synthetic/mic corpus):**
   - `base.en` CUDA `int8_float16`: **`0.2267s`** median (`p95 0.2915s`), WER `11.57%`, entity match `90.91%`.
   - `base.en` CPU `int8` (`t=4`): `1.6525s` median (plugged baseline: `0.6385s`), WER `12.50%`, entity match `86.36%`.
   - `small` CPU `int8` (`t=4`): `4.9167s` median, WER `8.86%`, entity match `100.0%`.
   - Silence/noise false-speech rate: **`0.0%`**.
3. **RAG Accuracy (`rag_baseline.json -> rag_step5_rag.json`, 15+ queries):** Uncached search **`17.1 ms`**, cached **`2.6 ms`**, `Recall@1 = 1.000`, `Recall@3 = 1.000`, `MRR = 1.000`, `factual_accuracy = 1.000`, `unknown_rejection_rate = 1.000`.
4. **Qwen3 1.7B Orchestration Accuracy (`orch_step4_orch.json` / `orch_step4_orch2.json` & `phase58_eval_results.json`):**
   - 50 Dev cases: **`90.0–92.0%`** pass (`92.0–94.0%` tool selection); 20 Held-out cases: **`80.0%`** pass (`90.0%` tool selection); `0` unconfirmed side effects.
   - 30-case QA tool eval: `76.67%` completion (`77.27%` tool selection, `100%` valid args when called, `100%` correct no-tool rate, `0` prompt-injection bookings).
   - **Real 10-Scenario Integration Failures (`step8_10_scenarios.json`):** Passed `s1_normal`, `s2_memory`, `s3_rag`, `s5_ext_read`, `s8_multi_intent`, `s9_ssrf_blocked`, `s10_cross_session_isolated`; **Failed** live stochastic Qwen runs on `s4_builtin`, `s6_confirm_flow`, `s7_rag_plus_tool`, `s9_unk_ord_safe`.

---

## 8. Critical Known Issues, Drifts, and Unfinished Items

1. **Missing Repository `LICENSE` File:** Project claims open-source status without a root `LICENSE`; `phonemizer`/`eSpeak NG` carries `GPL-3.0`.
2. **Broken `.github/workflows/ci.yml` Dependency List:** Manual `pip install` omits `kokoro-onnx`, `onnxruntime`, `sentence-transformers`, `transformers`, `cryptography`, `pypdf`, `jsonschema`, and Ruff check skips `alembic/` & `experiments/`.
3. **`.env.example` Default Drift:** Lists `STT_DEVICE=cpu`, `TTS_ONNX_INTRA_OP_THREADS=8`, `RETRIEVAL_SIMILARITY_THRESHOLD=0.50` while `backend/core/config.py` defaults to `auto`, `4`, and `0.45`.
4. **Qwen3 1.7B Tool Reliability Ceiling:** Struggles intermittently with mixed RAG+tool, multi-turn confirmation flows, trivial mental math shortcuts, LaTeX formatting in spoken output, and verbatim echoing of adversarial text inside retrieved passages. Larger alternatives (`qwen3:4b`, `qwen2.5:3b`) exist in schema allowlists but remain unbenchmarked/unpulled.
5. **Single-Worker MVP Ceiling:** `VoiceTicketManager`, `InMemoryRateLimiter`, `MetricsCollector`, `SessionLockManager`, `KnowledgeCache`, `IngestionManager`, and SQLite prevent running Uvicorn with `--workers > 1`.
6. **Voice & Modal Gaps:** Half-duplex only (no barge-in/AEC), English-only default STT/embeddings, no Hindi TTS support, no OCR for scanned PDFs, and browser Playground UI interactions require manual end-to-end mic verification (`test_websocket.py` validates static assets & WS protocol, not live Chrome DOM clicks).

---

## 9. Non-Negotiable Architecture Rules for Future Development

When advising or implementing Phase 6+ features, preserve these invariants:
1. Keep **API key scopes backwards-compatible**—never auto-grant newly invented scopes to existing `api_keys` rows.
2. Keep **credentials JWT-only** and maintain **fail-closed `CREDENTIAL_ENCRYPTION_KEY`** + **SSRF IP pinning**.
3. Keep **session configuration immutable** (`sessions.snapshot_*`) for running conversations, while re-checking live ownership and `is_active` flags at every RAG query and tool confirmation.
4. Preserve **auth separation & identity boundary** (`apply_assistant_identity_boundary`, never inject developer display name as end-user name).
5. **Do not load multiple heavy models simultaneously** into 4 GB VRAM or 16 GB RAM without changing hardware assumptions.
6. Update `.github/workflows/ci.yml`, `.env.example`, and add `LICENSE` before cutting public releases or building Phase 6 features.

---

## 10. Complete Module-by-Module Codebase Directory & Symbol Reference

Every project-owned Python and JavaScript module in `c:\Users\hp\voice-ai-platform` is catalogued below so new architectural plans map directly onto existing files without duplicate services:

### 10.1 Core & Entry Modules (`backend/` root & `backend/core/`, `1,672` LOC)
| File | LOC | Primary Symbols & Responsibilities |
| :--- | :---: | :--- |
| `backend/main.py` | 308 | App factory, pre-import OpenMP/MKL env vars (`OMP_WAIT_POLICY=PASSIVE`, `KMP_BLOCKTIME=0`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`), lifespan startup/shutdown (`ModelManager`, `IngestionManager`, `VoiceTicketManager`, `KnowledgeCache`, `SessionLockManager`, `WebSocketManager`, `InMemoryRateLimiter`, `MetricsCollector`), CORS & security header middleware, `/playground` static mount, 18 router mounts |
| `backend/cli.py` | 114 | Local admin CLI (`python -m backend.cli create-user --email ... --name ... --admin` & `assign-legacy-agents --user-id ...`) |
| `backend/core/config.py` | 198 | Pydantic `Settings` (`get_settings()`): 77 env fields across Auth, Rate Limits, Profiles, Ollama/LLM, STT, TTS, VAD, WS, Concurrency, Context, Knowledge, Embeddings, Retrieval, RAG, Tools, Credentials, HTTP SSRF, DB |
| `backend/core/database.py` | 62 | `create_db_engine()`, `SessionLocal`, `get_db()`, SQLite `PRAGMA foreign_keys=ON` connect hook |
| `backend/core/dependencies.py` | 206 | FastAPI OpenAPI `HTTPBearer(scheme_name="BearerAuth")`, `APIKeyHeader(scheme_name="DeveloperAPIKey")`, `Principal`, `get_current_principal()`, `require_jwt_user()`, `require_scopes(*scopes)` |
| `backend/core/errors.py` | 143 | Standardized sanitized error envelope handlers (`{"error": {"code", "message", "request_id"}, "detail": "..."}`) stripping secrets, tracebacks, and disk paths |
| `backend/core/metrics.py` | 144 | `MetricsCollector` recording bounded latency samples (`avg_ms`, `p95_ms`, `max_ms`), status class counters, auth failures, rate-limit hits, WS & inference concurrency |
| `backend/core/profiles.py` | 150 | `MODEL_PROFILES` (`fast`, `balanced`, `high_accuracy`), `resolve_profile_spec()`, `validate_stt_language_compatibility()`, `tts_hindi_supported=False` explicit metadata |
| `backend/core/rate_limiter.py` | 132 | `InMemoryRateLimiter` (10k bounded LRU sliding-window buckets), `extract_client_ip()` honoring `X-Forwarded-For` only when `TRUST_PROXY_HEADERS=true` |
| `backend/core/security.py` | 215 | `PasswordHash` Argon2id (`pwdlib`), JWT sign/verify (`HS256`, `iss`, `aud`, `exp`, `type`), SHA-256 `omni_rt_` / `omni_` digests, 10 `SUPPORTED_API_SCOPES`, `validate_auth_settings()` |

### 10.2 Router Modules (`backend/routes/`, `4,869` LOC across `18` routers)
- `auth.py` (275): `register`, `login`, `refresh`, `logout`, `me`.
- `api_keys.py` (160): CRUD + revocation for scoped `omni_` developer API keys (JWT required).
- `health.py` (135): `/health`, `/health/ready`, `/health/models`.
- `metrics.py` (29): Authenticated `/metrics` telemetry summary.
- `models.py` (213): `/models` catalogue, `/models/warmup`, `/models/embeddings/warmup`.
- `agents.py` (299): Owner-scoped agent CRUD + soft delete (`is_active=false`).
- `chat.py` (221): Stateless `/chat` and `/chat/stream` (SSE).
- `stt.py` (119): Standalone `/stt` WAV upload transcription.
- `tts.py` (128): Standalone `/tts` 24 kHz `audio/wav` synthesis.
- `voice.py` (177): Stateless `/voice` WAV -> WAV end-to-end inference with latency/RAG/Tool headers.
- `sessions.py` (724): Stateful session CRUD, immutable snapshots, `/messages`, `/end`, `/token` (WS ticket), stateful `/chat`, `/chat/stream`, `/voice`.
- `websocket.py` (651): `WS /ws/voice/{session_id}` origin checks, single-use ticket auth (`<= 5s`), rate/concurrency limits, VAD turn scheduling, live streaming audio & control frames.
- `knowledge_bases.py` (318): KB CRUD + soft deactivation + `/agents/{id}/knowledge-bases` attachments.
- `documents.py` (431): Document streaming upload (`.pdf`, `.txt`, `.md`), paginated list/chunks, status polling, manual `/process` retry, cascade delete.
- `retrieval.py` (218): Semantic search on `/knowledge-bases/{id}/search` and `/agents/{id}/knowledge/search`.
- `tools.py` (334): `/tools/builtins`, tool CRUD, `/agents/{id}/tools` bindings.
- `credentials.py` (196): JWT-only `MultiFernet` credential CRUD, secret rotation, revocation (`403` for API keys).
- `tool_executions.py` (233): Execution audit listing + atomic `/confirm` and `/reject`.

### 10.3 Service Layer Modules (`backend/services/`, `11,560` LOC across `32` implementation files)
- **Conversation & Voice Core:** `agent_service.py` (323), `session_service.py` (347, includes `SessionLockManager`), `context_manager.py` (225, `ContextManager` + `apply_assistant_identity_boundary`), `conversation_service.py` (1,204, stateful chat/SSE/voice), `realtime_voice_service.py` (928, concurrent WS pipeline + `SentenceBuffer` + TTS worker thread), `audio_buffer.py` (144, PCM16 <-> Float32 & 512-sample pre-buffer), `websocket_manager.py` (128, serialized JSON/binary sender & duplicate session guard), `voice_ticket_service.py` (121, single-use in-memory ticket store).
- **Inference Wrappers:** `model_manager.py` (725, thread-safe single-slot provider lifecycle & `BoundedSemaphore(1)`), `llm_service.py` (600, stateless/SSE Ollama orchestration), `stt_service.py` (169, WAV/energy/language guards), `tts_service.py` (43), `voice_service.py` (266, voice pipeline validation & WAV responses).
- **Knowledge & RAG Pipeline:** `knowledge_base_service.py` (287), `document_service.py` (284), `storage_service.py` (284, traversal/symlink-safe owner/KB directories & quotas), `ingestion_manager.py` (265, bounded background queue + crash recovery + voice yield), `document_processor.py` (329, atomic extraction->chunk->embed->DB commit), `text_extractor.py` (229, `pypdf` + UTF-8/BOM TXT/MD normalization), `text_chunker.py` (307, BGE WordPiece token splitter), `embedding_service.py` (82, `float32_le` serializer/validator), `knowledge_cache.py` (210, 32 MB matrix LRU + 128-entry query cache), `vector_search_service.py` (799, exact NumPy cosine + lexical boost + batched scan fallback), `retrieval_service.py` (434, authorized query API), `retrieval_policy.py` (164, greeting skip & follow-up expansion), `rag_context_builder.py` (124, `[UNTRUSTED_KNOWLEDGE_EVIDENCE]` wrapper & Qwen token cap), `rag_service.py` (459, unified RAG turn prep & fallback).
- **Tools, Security & Agent Orchestration:** `tool_registry.py` (423, 5 approved builtins), `tool_service.py` (489, tool CRUD + smart delete + schema/config validation), `credential_service.py` (278, `MultiFernet` encrypt/rotate/mask), `http_tool_service.py` (605, `_PinnedIPNetworkBackend`, SSRF allowlists, HMAC webhooks, response caps, recursive redaction), `tool_executor.py` (471, validation, live re-checks, state transitions, secret stripping), `tool_confirmation_service.py` (222, atomic single-use confirm/reject), `agent_orchestrator.py` (668, unified RAG + bounded 2-round / 3-call Ollama native tool loop).
- **Auth Services:** `auth_service.py` (281, Argon2id, login, refresh family rotation, logout), `api_key_service.py` (160).

---

## 11. Complete Endpoint Inventory & Auth Matrix (`74` Total Routes / `53` Unique Paths)

| Method & Path | Handler (`backend/routes/...`) | Request Schema | Response Schema | Auth & Scopes |
| :--- | :--- | :--- | :--- | :--- |
| `GET /` | `main.root` | — | JSON service info | Public |
| `GET /playground` | `main.playground` | — | HTML page | Public |
| `GET /api/v1/health` | `health.health_check` | — | `HealthResponse` | Public |
| `GET /api/v1/health/ready` | `health.readiness_check` | — | `ReadinessResponse` | Public |
| `GET /api/v1/health/models` | `health.models_health_check` | — | `ModelsHealthResponse` | Any Principal |
| `GET /api/v1/metrics` | `metrics.get_metrics_endpoint` | — | `dict` telemetry | Any Principal |
| `GET /api/v1/models` | `models.list_models` | — | `ModelsCatalogueResponse` | Any Principal |
| `POST /api/v1/models/warmup` | `models.warmup_models_endpoint` | Query `?include_embeddings` | `ModelsHealthResponse` | `inference:execute` |
| `POST /api/v1/models/embeddings/warmup` | `models.warmup_embeddings_endpoint` | — | `ModelsHealthResponse` | `knowledge:write` |
| `POST /api/v1/auth/register` | `auth.register_endpoint` | `UserRegisterRequest` | `UserResponse` | Public (Flag-gated) |
| `POST /api/v1/auth/login` | `auth.login_endpoint` | `UserLoginRequest` | `TokenResponse` + Cookie | Public (10/min) |
| `POST /api/v1/auth/refresh` | `auth.refresh_endpoint` | `RefreshTokenRequest \| None` | `TokenResponse` + Cookie | Public (Token/Cookie) |
| `POST /api/v1/auth/logout` | `auth.logout_endpoint` | `RefreshTokenRequest \| None` | `LogoutResponse` | Public |
| `GET /api/v1/auth/me` | `auth.me_endpoint` | — | `UserResponse` | JWT Only (`BearerAuth`) |
| `POST /api/v1/api-keys` | `api_keys.create_api_key_endpoint` | `APIKeyCreateRequest` | `APIKeyCreateResponse` | JWT Only (`BearerAuth`) |
| `GET /api/v1/api-keys` | `api_keys.list_api_keys_endpoint` | — | `APIKeyListResponse` | JWT Only (`BearerAuth`) |
| `GET /api/v1/api-keys/{key_id}` | `api_keys.get_api_key_endpoint` | — | `APIKeyResponse` | JWT Only (`BearerAuth`) |
| `DELETE /api/v1/api-keys/{key_id}` | `api_keys.revoke_api_key_endpoint` | — | `204 No Content` | JWT Only (`BearerAuth`) |
| `POST /api/v1/agents` | `agents.create_agent` | `AgentCreate` | `AgentResponse` | `agents:write` |
| `GET /api/v1/agents` | `agents.list_agents` | Query pagination/filters | `AgentListResponse` | `agents:read` |
| `GET /api/v1/agents/{agent_id}` | `agents.get_agent` | — | `AgentResponse` | `agents:read` |
| `PATCH /api/v1/agents/{agent_id}` | `agents.update_agent` | `AgentUpdate` | `AgentResponse` | `agents:write` |
| `DELETE /api/v1/agents/{agent_id}` | `agents.delete_agent` | — | `204 No Content` | `agents:write` |
| `POST /api/v1/stt` | `stt.transcribe_audio_endpoint` | Multipart WAV + model hints | `STTResponse` | `inference:execute` |
| `POST /api/v1/tts` | `tts.synthesize_speech_endpoint` | `TTSRequest` | `audio/wav` stream | `inference:execute` |
| `POST /api/v1/chat` | `chat.chat_endpoint` | `ChatRequest` | `ChatResponse` | `inference:execute` |
| `POST /api/v1/chat/stream` | `chat.chat_stream_endpoint` | `ChatRequest` | SSE `text/event-stream` | `inference:execute` |
| `POST /api/v1/voice` | `voice.voice_inference_endpoint` | Multipart WAV + agent | `audio/wav` + Headers | `inference:execute` |
| `POST /api/v1/sessions` | `sessions.create_session_endpoint` | `SessionCreate` | `SessionResponse` | `sessions:write` |
| `GET /api/v1/sessions` | `sessions.list_sessions_endpoint` | Query filters | `SessionListResponse` | `sessions:read` |
| `GET /api/v1/sessions/{session_id}` | `sessions.get_session_endpoint` | — | `SessionResponse` | `sessions:read` |
| `GET /api/v1/sessions/{session_id}/messages` | `sessions.list_session_messages_endpoint` | Pagination | `MessageListResponse` | `sessions:read` |
| `POST /api/v1/sessions/{session_id}/end` | `sessions.end_session_endpoint` | `SessionEndRequest` | `SessionResponse` | `sessions:write` |
| `POST /api/v1/sessions/{session_id}/token` | `sessions.issue_session_voice_ticket_endpoint` | — | `VoiceTicketResponse` | `sessions:write`, `inference:execute` |
| `POST /api/v1/sessions/{session_id}/chat` | `sessions.session_chat_endpoint` | `SessionChatRequest` | `SessionChatResponse` | `sessions:write`, `inference:execute` |
| `POST /api/v1/sessions/{session_id}/chat/stream` | `sessions.session_chat_stream_endpoint` | `SessionChatRequest` | SSE `text/event-stream` | `sessions:write`, `inference:execute` |
| `POST /api/v1/sessions/{session_id}/voice` | `sessions.session_voice_endpoint` | Multipart WAV | `audio/wav` + Headers | `sessions:write`, `inference:execute` |
| `POST /api/v1/knowledge-bases` | `knowledge_bases.create_knowledge_base_endpoint` | `KnowledgeBaseCreate` | `KnowledgeBaseResponse` | `knowledge:write` |
| `GET /api/v1/knowledge-bases` | `knowledge_bases.list_knowledge_bases_endpoint` | Query filters | `KnowledgeBaseListResponse` | `knowledge:read` |
| `GET /api/v1/knowledge-bases/{knowledge_base_id}` | `knowledge_bases.get_knowledge_base_endpoint` | — | `KnowledgeBaseResponse` | `knowledge:read` |
| `PATCH /api/v1/knowledge-bases/{knowledge_base_id}` | `knowledge_bases.update_knowledge_base_endpoint` | `KnowledgeBaseUpdate` | `KnowledgeBaseResponse` | `knowledge:write` |
| `DELETE /api/v1/knowledge-bases/{knowledge_base_id}` | `knowledge_bases.delete_knowledge_base_endpoint` | — | `204 No Content` | `knowledge:write` |
| `POST /api/v1/agents/{agent_id}/knowledge-bases` | `knowledge_bases.attach_agent_knowledge_base_endpoint` | `AgentKnowledgeBaseAttachRequest` | `KnowledgeBaseResponse` | `agents:write`, `knowledge:read` |
| `GET /api/v1/agents/{agent_id}/knowledge-bases` | `knowledge_bases.list_agent_knowledge_bases_endpoint` | — | `AgentKnowledgeBaseListResponse` | `agents:read`, `knowledge:read` |
| `DELETE /api/v1/agents/{agent_id}/knowledge-bases/{knowledge_base_id}` | `knowledge_bases.detach_agent_knowledge_base_endpoint` | — | `204 No Content` | `agents:write`, `knowledge:read` |
| `POST /api/v1/knowledge-bases/{knowledge_base_id}/documents` | `documents.upload_document_endpoint` | Multipart File | `DocumentResponse` | `knowledge:write` |
| `GET /api/v1/knowledge-bases/{knowledge_base_id}/documents` | `documents.list_documents_endpoint` | Query filters | `DocumentListResponse` | `knowledge:read` |
| `GET /api/v1/documents/{document_id}` | `documents.get_document_endpoint` | — | `DocumentResponse` | `knowledge:read` |
| `DELETE /api/v1/documents/{document_id}` | `documents.delete_document_endpoint` | — | `204 No Content` | `knowledge:write` |
| `GET /api/v1/documents/{document_id}/status` | `documents.get_document_status_endpoint` | — | `DocumentStatusResponse` | `knowledge:read` |
| `POST /api/v1/documents/{document_id}/process` | `documents.process_document_endpoint` | — | `DocumentProcessResponse` | `knowledge:write` |
| `GET /api/v1/documents/{document_id}/chunks` | `documents.list_document_chunks_endpoint` | Pagination | `DocumentChunkListResponse` | `knowledge:read` |
| `POST /api/v1/knowledge-bases/{knowledge_base_id}/search` | `retrieval.search_knowledge_base_endpoint` | `SemanticSearchRequest` | `SemanticSearchResponse` | `knowledge:read` |
| `POST /api/v1/agents/{agent_id}/knowledge/search` | `retrieval.search_agent_knowledge_endpoint` | `SemanticSearchRequest` | `SemanticSearchResponse` | `agents:read`, `knowledge:read` |
| `GET /api/v1/tools/builtins` | `tools.list_builtin_tools_endpoint` | — | `list` builtin descriptors | `tools:read` |
| `POST /api/v1/tools` | `tools.create_tool_endpoint` | `ToolCreate` | `ToolResponse` | `tools:write` |
| `GET /api/v1/tools` | `tools.list_tools_endpoint` | Query filters | `ToolListResponse` | `tools:read` |
| `GET /api/v1/tools/{tool_id}` | `tools.get_tool_endpoint` | — | `ToolResponse` | `tools:read` |
| `PATCH /api/v1/tools/{tool_id}` | `tools.update_tool_endpoint` | `ToolUpdate` | `ToolResponse` | `tools:write` |
| `DELETE /api/v1/tools/{tool_id}` | `tools.delete_tool_endpoint` | — | `204 No Content` | `tools:write` |
| `POST /api/v1/agents/{agent_id}/tools` | `tools.attach_agent_tool_endpoint` | `AgentToolAttachRequest` | `ToolResponse` | `agents:write`, `tools:write` |
| `GET /api/v1/agents/{agent_id}/tools` | `tools.list_agent_tools_endpoint` | — | `AgentToolListResponse` | `agents:read`, `tools:read` |
| `DELETE /api/v1/agents/{agent_id}/tools/{tool_id}` | `tools.detach_agent_tool_endpoint` | — | `204 No Content` | `agents:write`, `tools:write` |
| `POST /api/v1/credentials` | `credentials.create_credential_endpoint` | `ToolCredentialCreate` | `ToolCredentialResponse` | JWT Only (`BearerAuth`) |
| `GET /api/v1/credentials` | `credentials.list_credentials_endpoint` | Query filters | `ToolCredentialListResponse` | JWT Only (`BearerAuth`) |
| `GET /api/v1/credentials/{credential_id}` | `credentials.get_credential_endpoint` | — | `ToolCredentialResponse` | JWT Only (`BearerAuth`) |
| `PATCH /api/v1/credentials/{credential_id}` | `credentials.update_credential_endpoint` | `ToolCredentialUpdate` | `ToolCredentialResponse` | JWT Only (`BearerAuth`) |
| `DELETE /api/v1/credentials/{credential_id}` | `credentials.delete_credential_endpoint` | — | `204 No Content` | JWT Only (`BearerAuth`) |
| `GET /api/v1/tool-executions` | `tool_executions.list_tool_executions_endpoint` | Query filters | `ToolExecutionListResponse` | `tools:read` |
| `GET /api/v1/sessions/{session_id}/tool-executions` | `tool_executions.list_session_tool_executions_endpoint` | Query filters | `ToolExecutionListResponse` | `sessions:read`, `tools:read` |
| `GET /api/v1/tool-executions/{execution_id}` | `tool_executions.get_tool_execution_endpoint` | — | `ToolExecutionResponse` | `tools:read` |
| `POST /api/v1/tool-executions/{execution_id}/confirm` | `tool_executions.confirm_tool_execution_endpoint` | `ToolConfirmationDecisionRequest` | `ToolExecutionResponse` | `tools:execute` |
| `POST /api/v1/tool-executions/{execution_id}/reject` | `tool_executions.reject_tool_execution_endpoint` | `ToolConfirmationDecisionRequest` | `ToolExecutionResponse` | `tools:execute` |
| `WS /ws/voice/{session_id}` | `websocket.voice_websocket_endpoint` | WS Ticket + PCM16 + JSON | JSON Events + PCM16 | Single-use WS Ticket (`<= 5s`) |

---

## 12. Automated Test Suite Coverage (`31` Modules, `129` Verified Passing Tests)

Latest live execution: `.\.venv\Scripts\python.exe -m pytest tests -v` -> **`129 passed in 85.10s`** using isolated `tmp_path` SQLite DBs & deterministic fakes:

| Test File (`tests/`) | Count | Verified Coverage |
| :--- | :---: | :--- |
| `test_database.py` | 12 | Connectivity, Alembic upgrade/downgrade roundtrip, FK enforcement, agent soft delete |
| `test_agents.py` | 8 | CRUD, validation, pagination/search, partial nulls, rollback, Swagger tags |
| `test_model_manager.py` | 8 | Lazy single-slot loading, concurrency limits, timeouts, warmup, health states |
| `test_auth.py` | 7 | Secret length enforcement, Swagger dual-security, Argon2id, JWT, refresh replay, CLI bootstrap |
| `test_inference.py` | 7 | `/stt`, `/tts`, `/chat`, `/chat/stream` (SSE), `/voice`, 503/capacity errors |
| `test_profiles_and_onnx.py` | 7 | 3 profiles, Hindi warning, English validation, snapshot preservation, ONNX fallback, hotwords |
| `test_conversation.py` | 6 | Multi-turn memory, cross-session isolation, SSE, voice persistence, lock 409 conflict |
| `test_phase58_hardening.py` | 6 | Silence rejection, tiny TTS segment merging, schema coercion, hybrid lexical retrieval, WS `playback_done`, recursive redaction |
| `test_context_manager.py` | 5 | FIFO turn trimming, overflow check, `apply_assistant_identity_boundary` |
| `test_hardening.py` | 5 | Security headers, CORS, sanitized errors, rate limits, XFF trust guard, WS caps, metrics |
| `test_realtime_voice.py` | 5 | WS streaming turn order, capacity recovery, 2-session isolation, SentenceBuffer split, hallucination guard |
| `test_sessions.py` | 5 | Lifecycle transitions, deterministic sequence ordering, snapshots, lock cleanup |
| `test_websocket.py` | 5 | AudioBuffer PCM conversion, origin/duplicate socket guards, malformed binary, playground assets, false speech |
| `test_authorization.py` | 4 | Unauth rejection, cross-user IDOR blocking, API key scope enforcement, WS tickets |
| `test_knowledge_bases.py` | 4 | KB CRUD, search/active filter, deactivation, cross-tenant attachment block |
| `test_tool_calling.py` | 4 | Draft-2020-12 schema checks, canonical hashing, Ollama native parser, `think=false` payload |
| `test_document_processing.py` | 3 | `pypdf` pages, encrypted/scanned/limit rejection, TXT/MD BOM normalization |
| `test_embeddings.py` | 3 | CPU provider thread reuse, `float32_le` binary format validation, dimension checks |
| `test_http_tools.py` | 3 | `MultiFernet` fail-closed/rotation/masking, SSRF IP/metadata/DNS checks, local HTTP redirects/oversize/timeouts |
| `test_ingestion_pipeline.py` | 3 | Upload -> ready atomic commit, scanned failure, restart recovery, deletion cancellation & voice yield |
| `test_tool_execution.py` | 3 | Builtins (`calculate`, datetime, units, demo slots), KB scoping, confirmation replay/expiry/hash tamper |
| `test_tools.py` | 3 | Builtin catalogue, tool CRUD validation, soft delete preserving history, `tools:*` scopes |
| `test_documents.py` | 2 | Multipart dedup, traversal guard, quota cleanup, cascade deletion |
| `test_rag_context.py` | 2 | Phatic greeting skip, follow-up query expansion, untrusted boundaries & ordering |
| `test_text_chunker.py` | 2 | Section headings/pages, tokenizer ceiling (`<= 450` tokens) |
| `test_vector_search.py` | 2 | Cosine ranking correctness, cache LRU & immediate invalidation on changes |
| `test_agent_orchestrator.py` | 1 | Combined RAG + tool calling + confirmation + prompt injection + voice channels |
| `test_rag.py` | 1 | Stateless/stateful/SSE RAG config & instant post-delete revocation |
| `test_rag_voice_integration.py` | 1 | REST WAV headers & WS RAG events (`retrieval_*`, `knowledge_sources`) |
| `test_retrieval.py` | 1 | Semantic search endpoints (`/knowledge-bases/{id}/search`, `/agents/{id}/knowledge/search`) |
| `test_tool_authorization.py` | 1 | Cross-tenant isolation & live permission revocation mid-flow |

---

## 13. Hardware & Operational Constraints Summary

1. **Compute Profile (`i5-12500H` / `16 GB RAM` / `RTX 3050 4 GB VRAM`):** Ollama (`qwen3:1.7b`, ~`1.4 GB` VRAM) + Faster Whisper `base.en` (`int8_float16` CUDA) sit near practical 4 GB VRAM limits, while BGE embeddings and Kokoro ONNX share host CPU/RAM (~`1.15–1.20 GB` RSS warm). Windows battery-saver mode reduces Kokoro ONNX speed sharply (RTF `0.28` plugged vs `1.80` throttled).
2. **Operational Commands to Reproduce Clean State:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip check
   .\.venv\Scripts\alembic.exe current
   .\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments
   .\.venv\Scripts\python.exe -m pytest tests -v
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
   ```
3. **First Priorities on Resumption:**
   - **Step A (Repo Hygiene):** Add root `LICENSE`, fix `.github/workflows/ci.yml` missing dependencies + Ruff targets, and align `.env.example` defaults with `backend/core/config.py`.
   - **Step B (Phase 5.8 Closeout):** Resolve `qwen3:1.7b` failures in `step8_10_scenarios.json` (`s4_builtin`, `s6_confirm_flow`, `s7_rag_plus_tool`, `s9_unk_ord_safe`), benchmark `qwen3:4b` or `qwen2.5:3b` if VRAM permits, and run manual/Playwright live Chrome verification of `/playground`.
   - **Step C (Phase 6 Buildout):** Select sequence between SaaS React/Next.js dashboard vs Docker/PostgreSQL/Redis multi-worker extraction vs full-duplex barge-in/telephony.
