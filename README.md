# OmniPlay — Self-Hosted Voice AI Platform

An open-source, local-first voice AI platform designed as a self-hosted alternative to platforms such as OmniDimension and Vapi. Developers can run speech-to-text, LLM reasoning, voice activity detection, and text-to-speech entirely on local hardware without mandatory paid cloud APIs.

---

## Completed Milestones (Phases 1–3)

- **Phase 1 — Local AI Component Validation (`experiments/`):**
  - Validated local Ollama inference (`qwen3:1.7b`), streaming TTFT/throughput benchmarking, Faster Whisper Small (`cpu`, `int8`), Kokoro 82M (`af_heart`, `24 kHz`), and SoundDevice audio I/O.
- **Phase 2 — Modular Voice Engine (`engine/`):**
  - Extracted reusable components:
    - `engine/audio.py` — `AudioEngine` with Silero VAD speech start/end detection and playback.
    - `engine/llm.py` — `LLMProvider` with Ollama streaming, warm-up, and bounded conversation memory.
    - `engine/tts.py` — `TTSProvider` with Kokoro chunk streaming under `@torch.inference_mode()`.
    - `engine/text_buffer.py` — `SentenceBuffer` for low-latency sentence chunking during LLM streaming.
- **Phase 3 — Continuous & Streaming Voice Assistants:**
  - Built `experiments/continuous_assistant.py` (VAD-triggered half-duplex loop) and `experiments/streaming_assistant.py` (multi-threaded producer-consumer streaming pipeline with bounded queues and PyTorch CPU thread tuning).
  - Run the streaming prototype from the project root:
    ```powershell
    python -m experiments.streaming_assistant
    ```

---

## Phase 4.1 — Backend Foundation Architecture

The backend follows a lightweight **modular monolith** architecture built with FastAPI and Pydantic Settings:

```text
voice-ai-platform/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI app factory, router registration, logging
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py        # Pydantic Settings (.env & environment overrides)
│   │   └── database.py      # SQLAlchemy 2.x engine, SessionLocal, get_db()
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── agents.py        # Agent CRUD & soft-deletion APIs (/api/v1/agents)
│   │   ├── chat.py          # Stateless & SSE chat inference (/api/v1/chat*)
│   │   ├── health.py        # Liveness (/health), DB (/health/ready), AI (/health/models)
│   │   ├── models.py        # Configured model catalogue (/api/v1/models)
│   │   ├── sessions.py      # Session lifecycle & stateful chat/voice (/api/v1/sessions*)
│   │   ├── stt.py           # Speech-to-Text upload API (/api/v1/stt)
│   │   ├── tts.py           # Text-to-Speech WAV synthesis (/api/v1/tts)
│   │   ├── voice.py         # End-to-end voice-to-voice API (/api/v1/voice)
│   │   └── websocket.py     # Real-time WebSocket voice route (WS /ws/voice/{session_id})
│   ├── schemas/
│   │   ├── __init__.py      # Typed Pydantic response schemas
│   │   ├── agent.py         # AgentCreate, AgentUpdate, AgentResponse, AgentListResponse
│   │   ├── chat.py          # ChatRequest, ChatResponse, ChatMetrics
│   │   ├── message.py       # MessageCreate, MessageResponse
│   │   ├── session.py       # SessionCreate, SessionResponse
│   │   ├── stt.py           # STTResponse
│   │   ├── tts.py           # TTSRequest
│   │   ├── voice.py         # VoiceResponseHeaders
│   │   └── websocket.py     # WebSocket protocol control & ready/error schemas
│   ├── models/
│   │   ├── __init__.py      # Shared model exports registered on Base.metadata
│   │   ├── base.py          # DeclarativeBase + naming conventions + UTC helper
│   │   ├── agent.py         # Agent ORM model (agents)
│   │   ├── session.py       # ConversationSession ORM model (sessions)
│   │   └── message.py       # Message ORM model (messages)
│   └── services/
│       ├── __init__.py
│       ├── agent_service.py          # Agent persistence & business logic
│       ├── audio_buffer.py           # PCM16 <-> Float32 & 512-sample VAD framing
│       ├── context_manager.py        # Bounded conversation history & token-budget trimming
│       ├── conversation_service.py   # Stateful multi-turn chat, SSE, and voice orchestration
│       ├── llm_service.py            # Stateless & SSE Ollama inference using agent config
│       ├── model_manager.py          # Thread-safe model lifecycle & bounded concurrency
│       ├── realtime_voice_service.py # Concurrent WS STT -> LLM -> SentenceBuffer -> TTS
│       ├── session_service.py        # Session CRUD, lifecycle transitions, & per-session locks
│       ├── stt_service.py            # WAV upload validation & Faster Whisper orchestration
│       ├── tts_service.py            # Kokoro WAV synthesis orchestration
│       ├── voice_service.py          # Voice-to-voice STT -> LLM -> TTS pipeline
│       └── websocket_manager.py      # Serialized WS writer, origin checks, & socket registry
├── frontend/
│   └── playground/          # Phase 4.7 browser voice client (HTML/CSS/JS + AudioWorklet)
├── alembic/                 # Database migrations (env.py + versions/)
├── alembic.ini
├── tests/                   # Automated pytest suite (isolated temporary SQLite DB)
├── engine/                  # Existing local voice AI engine (+ vad.py, stt.py)
├── experiments/             # Existing Phase 1–3 prototypes and benchmarks
├── .env.example             # Sample environment configuration
├── .gitignore
├── requirements.txt
└── README.md
```

Heavy AI models (Whisper, Kokoro, Silero VAD) are **not** loaded during FastAPI application startup in Phase 4.1, keeping server startup fast and lightweight.

---

## Installation

1. Activate the existing virtual environment (Python 3.12):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. (Optional) Copy `.env.example` to `.env` to override default configuration:
   ```powershell
   Copy-Item .env.example .env
   ```

---

## Running the Backend

Start the FastAPI development server from the project root (`C:\Users\hp\voice-ai-platform`):

```powershell
python -m uvicorn backend.main:app --reload
```

Interactive API documentation is available locally at:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

---

## Available API Endpoints (Phases 4.1–4.4)

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service overview (`name`, `version`, `status`, `documentation`). |
| `GET` | `/api/v1/health` | Application liveness check (`status`, `service`, `version`, `models_verified: false`). |
| `GET` | `/api/v1/health/ready` | Database readiness check (`SELECT 1`, returns HTTP 200 or 503; `models_verified: false`). |
| `GET` | `/api/v1/health/models` | Live Ollama connectivity & managed STT/TTS initialization states (never triggers lazy loading). |
| `GET` | `/api/v1/models` | Structured catalogue of configured local LLM, STT, TTS, and VAD components (`availability_verified: false`). |
| `POST` | `/api/v1/agents` | Create and persist a custom AI agent configuration (`201 Created`). |
| `GET` | `/api/v1/agents` | Paginated agent list (`limit`, `offset`, `search`, `is_active`, `include_inactive`). |
| `GET` | `/api/v1/agents/{agent_id}` | Retrieve full configuration for an active or inactive agent by UUID. |
| `PATCH` | `/api/v1/agents/{agent_id}` | Partial update for explicitly supplied agent fields (`200 OK`). |
| `DELETE` | `/api/v1/agents/{agent_id}` | Idempotent soft-delete (`is_active = false`, `204 No Content`). |
| `POST` | `/api/v1/stt` | Multipart WAV upload (`<= 10 MB`, `<= 30s`) transcribed via Faster Whisper Small. |
| `POST` | `/api/v1/tts` | Synthesize text into `audio/wav` (24 kHz PCM-16) via Kokoro 82M with latency headers. |
| `POST` | `/api/v1/chat` | Stateless single-turn agent-configured Qwen3 inference via Ollama. |
| `POST` | `/api/v1/chat/stream` | Incremental Server-Sent Events (`text/event-stream`) token streaming via Ollama. |
| `POST` | `/api/v1/voice` | End-to-end voice-to-voice (`Uploaded WAV -> Whisper -> Agent LLM -> Kokoro -> WAV`). |
| `POST` | `/api/v1/sessions` | Create an active conversation session with an immutable agent snapshot (`201 Created`). |
| `GET` | `/api/v1/sessions` | Paginated session list (`limit`, `offset`, `agent_id`, `status`). |
| `GET` | `/api/v1/sessions/{session_id}` | Retrieve conversation session details and snapshot settings. |
| `GET` | `/api/v1/sessions/{session_id}/messages` | Paginated chronological message history (`sequence_number ASC, created_at ASC`). |
| `POST` | `/api/v1/sessions/{session_id}/end` | End an active session (`completed` or `cancelled`, idempotent for same status). |
| `POST` | `/api/v1/sessions/{session_id}/chat` | Stateful multi-turn chat turn using bounded session history and Ollama. |
| `POST` | `/api/v1/sessions/{session_id}/chat/stream` | Stateful SSE streaming chat turn; persists turn atomically upon completion. |
| `POST` | `/api/v1/sessions/{session_id}/voice` | Stateful voice-to-voice (`WAV -> Whisper -> Session Context -> Qwen -> Kokoro -> WAV`). |

---

## Phase 4.2 — Database Architecture & Migrations

### Database Connection Management (`backend/core/database.py`)
- Uses synchronous **SQLAlchemy 2.x** (`create_engine`, `sessionmaker`, `get_db()`).
- Reads `DATABASE_URL` from centralized Pydantic Settings (`sqlite:///./voiceai.db` by default).
- Applies SQLite-specific `connect_args={"check_same_thread": False}` and `PRAGMA foreign_keys=ON` only when targeting SQLite.
- Does **not** auto-create tables at import time; schema evolution is managed exclusively via **Alembic**.

### ORM Models & Relationships (`backend/models/`)
- **`agents` (`Agent`):** Stores configurable voice AI agent profiles (`id` UUID PK, `name`, `description`, `system_prompt`, `llm_model`, `stt_model`, `tts_model`, `voice`, `language`, `temperature` constrained to `0.0..2.0`, `max_tokens` constrained to `1..4096`, `is_active`, UTC `created_at`/`updated_at`). Names are indexed and not required to be globally unique.
- **`sessions` (`ConversationSession`):** Tracks independent conversation sessions (`id` UUID PK, `agent_id` FK -> `agents.id`, `status` in `active|completed|failed|cancelled`, UTC `started_at`/`ended_at`). Uses `ON DELETE RESTRICT` to prevent accidental deletion of historical conversations if an agent removal is attempted (inactive agents should be disabled via `is_active = False`).
- **`messages` (`Message`):** Stores chronological text turns (`id` UUID PK, `session_id` FK -> `sessions.id` with `ON DELETE CASCADE`, `role` in `user|assistant|system`, `content`, UTC `created_at`), indexed on `(session_id, created_at)` for deterministic history retrieval. Raw audio recordings are not stored in the database.

### Alembic Migration Commands
```powershell
python -m alembic upgrade head
python -m alembic current
```

### Automated Testing (`tests/test_database.py`)
Tests use `pytest` with an isolated temporary SQLite database and never modify the development `voiceai.db`:
```powershell
python -m pytest -v
```

### Future PostgreSQL Migration Considerations
- Models use SQLAlchemy 2.x `Uuid(as_uuid=True)`, `DateTime(timezone=True)`, and explicit `MetaData` naming conventions so schemas migrate cleanly without application rewrites.
- SQLite `check_same_thread` and `PRAGMA foreign_keys=ON` hooks are guarded behind `is_sqlite_url(DATABASE_URL)` and skipped automatically for PostgreSQL URLs.
- To migrate to PostgreSQL, install a driver (such as `psycopg`), update `DATABASE_URL` in `.env`, and run `python -m alembic upgrade head`.

---

## Environment Configuration

All settings in `backend/core/config.py` can be overridden via environment variables or a local `.env` file (excluded from Git via `.gitignore`). See `.env.example` for the full list:

- **App:** `APP_NAME`, `APP_VERSION`, `API_PREFIX`, `APP_HOST`, `APP_PORT`
- **LLM (Ollama):** `OLLAMA_URL`, `LLM_MODEL`, `LLM_CONTEXT_SIZE`
- **STT (Faster Whisper):** `STT_MODEL`, `STT_DEVICE`, `STT_COMPUTE_TYPE`, `STT_CPU_THREADS`
- **TTS (Kokoro):** `TTS_MODEL`, `TTS_VOICE`, `TTS_DEVICE`, `TTS_SAMPLE_RATE`
- **Audio & VAD:** `AUDIO_SAMPLE_RATE`, `VAD_THRESHOLD`, `VAD_SILENCE_MS`
- **Database:** `DATABASE_URL` (`sqlite:///./voiceai.db`)

---

---

## Phase 4.3 — Custom AI Agent Management APIs

### Agent Configuration Fields
Each agent stores:
- `name` (required, 1–100 chars, non-unique), `description` (optional)
- `system_prompt` (required, non-empty)
- `llm_model` (default `qwen3:1.7b`), `stt_model` (default `small`), `tts_model` (default `hexgrad/Kokoro-82M`), `voice` (default `af_heart`), `language` (default `en`)
- `temperature` (`0.0` to `2.0`, default `0.3`), `max_tokens` (`1` to `4096`, default `60`), `is_active` (default `true`)

Creating or updating an agent validates selections against supported local models/voices and centralized configuration without loading AI models into memory.

### Example Request & Response (`POST /api/v1/agents`)
```json
{
  "name": "AI Interviewer",
  "description": "An AI assistant for technical interviews.",
  "system_prompt": "You are a technical interviewer. Ask one question at a time and provide constructive feedback.",
  "llm_model": "qwen3:1.7b",
  "stt_model": "small",
  "tts_model": "hexgrad/Kokoro-82M",
  "voice": "af_heart",
  "language": "en",
  "temperature": 0.3,
  "max_tokens": 60
}
```

### Soft Deletion & Reactivation
- `DELETE /api/v1/agents/{agent_id}` sets `is_active = false` without deleting rows, preserving all linked conversation `sessions` and `messages`.
- Repeated `DELETE` calls on an already inactive agent are idempotent and return `204 No Content`.
- Inactive agents are excluded from default `GET /api/v1/agents` results, remain inspectable via `GET /api/v1/agents/{agent_id}` (or `?is_active=false` / `?include_inactive=true`), and can be reactivated via `PATCH /api/v1/agents/{agent_id}` with `{"is_active": true}`.

---

---

## Phase 4.4 — AI Engine Integration & Inference APIs

### Model Lifecycle & Concurrency (`backend/services/model_manager.py`)
- **Single-process model ownership:** Run Uvicorn with a single worker (`python -m uvicorn backend.main:app --reload` without `--workers > 1`) so Whisper and Kokoro weights are not duplicated across worker processes.
- **Lazy thread-safe initialization:** Faster Whisper (`small`, CPU INT8) and Kokoro 82M (CPU) load lazily on first use with double-checked locking (or at startup when `PRELOAD_MODELS_ON_STARTUP=true`). PyTorch CPU threads are pinned to `PYTORCH_CPU_THREADS=4`.
- **Bounded concurrency:** Inference uses a `BoundedSemaphore(MAX_CONCURRENT_INFERENCE)` (default `1`) and a dedicated thread pool so synchronous ML inference never blocks FastAPI's async event loop. Capacity permits are released inside the worker thread's `finally:` block so timed-out requests do not prematurely admit new work while native inference is still running.
- **Database release before inference:** Agent configuration is copied into an immutable `AgentSnapshot` and the SQLAlchemy session is closed before running LLM or voice inference.

### Model Health Endpoint (`GET /api/v1/health/models`)
- Queries Ollama `/api/tags` and `/api/ps` with a short timeout (`OLLAMA_HEALTH_TIMEOUT_SECONDS=2.0`) to distinguish `installed` vs. actively `loaded` models.
- Reports actual managed STT/TTS states (`not_loaded`, `loading`, `ready`, `failed`) without triggering lazy initialization.

### Example Inference Requests (PowerShell)
```powershell
# 1. Check model readiness
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health/models"

# 2. Text-to-Speech (saves 24 kHz WAV)
Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/v1/tts" `
  -Method Post -ContentType "application/json" `
  -Body '{"text":"Welcome to our Voice AI Platform.","voice":"af_heart","speed":1.0}' `
  -OutFile "tts_sample.wav"

# 3. Speech-to-Text
curl.exe -X POST "http://127.0.0.1:8000/api/v1/stt" -F "audio=@tts_sample.wav" -F "language=en"

# 4. Stateless Agent Chat
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/chat" `
  -Method Post -ContentType "application/json" `
  -Body '{"agent_id":"<AGENT_UUID>","message":"Start my technical interview."}'

# 5. Streaming Chat (SSE over POST — use Fetch API or curl, not native EventSource)
curl.exe -N -X POST "http://127.0.0.1:8000/api/v1/chat/stream" `
  -H "Content-Type: application/json" `
  -d '{"agent_id":"<AGENT_UUID>","message":"Start my technical interview."}'

# 6. End-to-End Voice-to-Voice
curl.exe -X POST "http://127.0.0.1:8000/api/v1/voice" `
  -F "agent_id=<AGENT_UUID>" -F "audio=@tts_sample.wav" -o "voice_reply.wav"
```

### Testing Instructions
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

---

## Phase 4.5 — Persistent Conversation Sessions & Context Management

### Session Lifecycle & Configuration Snapshots
- New sessions created via `POST /api/v1/sessions` start as `active` (`ended_at = null`) and reject unknown (`404`) or inactive (`422`) agents.
- Each session captures an **immutable configuration snapshot** (`snapshot_system_prompt`, `snapshot_llm_model`, `snapshot_stt_model`, `snapshot_tts_model`, `snapshot_voice`, `snapshot_language`, `snapshot_temperature`, `snapshot_max_tokens`) so unrelated `PATCH /api/v1/agents/{id}` edits do not alter ongoing conversations.
- If an agent is deactivated (`DELETE /api/v1/agents/{id}`) while a session is `active`, new turns are rejected (`422`), while reading history and calling `/end` remain allowed.
- `POST /api/v1/sessions/{id}/end` transitions `active` -> `completed` or `cancelled`, records `ended_at`, and preserves all messages. Repeating `/end` with the same terminal status is idempotent (`200`), while conflicting transitions return `422`. Ended sessions reject new turns (`422`).
- Transient inference errors leave the session `active` so turns can be retried; incomplete or interrupted turns are never persisted as completed messages.

### Context Management (`backend/services/context_manager.py`)
- Loads historical `user`/`assistant` messages in deterministic order (`sequence_number ASC, created_at ASC, id ASC`), ignoring any stored `system` rows so system instructions always come exclusively from the session's authorized agent snapshot.
- Reserving space for the system prompt, current user message, `max_tokens`, and `CONTEXT_SAFETY_MARGIN_TOKENS` inside `LLM_CONTEXT_SIZE` (2048), it keeps up to `CONTEXT_MAX_HISTORY_TURNS` (10) recent turns and trims the **oldest complete turns** first using a conservative character-based estimation (`is_token_count_estimated=true`; not an exact tokenizer count). Trimming never deletes historical rows in SQLite.

### Per-Session Concurrency & Transactions
- `SessionLockManager` prevents overlapping turns or `/end` races on the **same** session (`409 Conflict`), while different sessions remain isolated.
- Read transactions are closed (`db.rollback(); db.close()`) before AI inference; successful turns are written in a short atomic transaction assigning sequential `sequence_number` values.
- `SessionLockManager` is an in-process single-worker guard and does not synchronize across multiple Uvicorn worker processes.

### Example Stateful Session Requests (PowerShell)
```powershell
# 1. Start a session for an active agent
$session = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/sessions" `
  -Method Post -ContentType "application/json" `
  -Body '{"agent_id":"<AGENT_UUID>"}'

# 2. Multi-turn stateful chat
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/sessions/$($session.id)/chat" `
  -Method Post -ContentType "application/json" -Body '{"message":"My name is Yash."}'

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/sessions/$($session.id)/chat" `
  -Method Post -ContentType "application/json" -Body '{"message":"What is my name?"}'

# 3. Retrieve persisted history
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/sessions/$($session.id)/messages"

# 4. End session
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/sessions/$($session.id)/end" `
  -Method Post -ContentType "application/json" -Body '{"status":"completed"}'
```

---

## Phase 4.6 & 4.7 — Real-Time WebSocket Voice Streaming & Browser Playground

### WebSocket Endpoint & Security
- **Endpoint:** `WS /ws/voice/{session_id}`
- Validates `Origin` against `WS_ALLOWED_ORIGINS` (`http://127.0.0.1:8000`, `http://localhost:8000`), session UUID, active session status, active agent status, and enforces one active WebSocket per `session_id` (`session_conflict` on duplicate).
- Enforces configurable `WS_INACTIVITY_TIMEOUT_SECONDS` (120s), `WS_MAX_CONNECTION_DURATION_SECONDS` (1800s), and `WS_PLAYBACK_ACK_TIMEOUT_SECONDS` (60s).

### Audio Encoding & Buffering
- **Client → Server (Binary):** Raw PCM signed 16-bit little-endian (`pcm_s16le`), mono, `16000 Hz`. `StreamingAudioBuffer` accepts arbitrary chunk sizes, slices exact `512`-sample frames (`32 ms`), keeps a `320 ms` (`10`-frame) rolling pre-buffer, and caps utterances at `30s` (`VAD_MAX_SPEECH_SECONDS`).
- **Server → Client (Binary):** Raw `pcm_s16le`, mono, `24000 Hz` emitted strictly between `audio_start` and `audio_end` via a serialized WebSocket writer and bounded outgoing queue (`WS_OUTGOING_AUDIO_QUEUE_SIZE=32`).

### WebSocket Message Protocol
- **Client JSON control events:** `start`, `stop`, `playback_done`, `ping`, `end_session` (`{"type": "end_session", "status": "completed"}`).
- **Server JSON events:** `ready`, `listening`, `speech_started`, `speech_ended`, `transcribing`, `transcript`, `thinking`, `assistant_text_delta`, `audio_start`, `audio_end`, `turn_completed`, `pong`, `error`, `session_ended`.

### Browser Voice Playground (`GET /playground`)
- Start the server (`.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload`) and open:
  - **`http://127.0.0.1:8000/playground`**
- Select an active agent, click **Start Session**, **Connect WS**, and **Start Mic**.
- Uses `AudioWorklet` (`frontend/playground/audio-worklet.js`) with streaming resampling from any browser capture rate to `16000 Hz PCM16` and Web Audio API scheduled playback at `24000 Hz`.
- Microphone capture requires HTTPS or a trusted localhost origin (`127.0.0.1` / `localhost`).

### Testing Commands
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

---

## Current Limitations (Phases 4.6–4.7)

- **Half-duplex communication:** Incoming mic audio is muted/ignored while the assistant is processing or speaking until `playback_done` (or `WS_PLAYBACK_ACK_TIMEOUT_SECONDS`). Silero VAD detects human speech but cannot distinguish intended user speech from external speakers without acoustic echo cancellation.
- **Utterance-level STT:** Faster Whisper runs once per VAD speech endpoint (`speech_ended`), while LLM tokens and Kokoro TTS audio stream incrementally via `SentenceBuffer`.
- **Single-worker & no authentication:** Keep bound to `127.0.0.1` with a single Uvicorn worker. Authentication and API keys belong to Phase 4.8.

---

## Upcoming Development Phases

- **Phase 4.8 & 4.9:** Authentication, API key management, WebSocket voice tickets, rate limiting, structured error envelopes, metrics, load testing, and CI.

---

## Phase 4.8 — Authentication, Authorization & API Key Management

### Three Credential Types
1. **User JWT Access Tokens (`Authorization: Bearer <token>`)** — Short-lived (default 15 minutes), signed via `JWT_SECRET_KEY`, validating signature, `exp`, `iss`, `aud`, and `type="access"`, paired with Argon2id password hashing and rotated `HttpOnly` refresh tokens (`7 days` default) with replay family revocation.
2. **Developer API Keys (`Authorization: ApiKey <omni_...>` or `X-API-Key: <omni_...>`)** — High-entropy keys prefixed `omni_`, displayed **once** at creation, stored solely as SHA-256 digests with identifying prefixes, and scoped to `agents:read`, `agents:write`, `sessions:read`, `sessions:write`, and `inference:execute`.
3. **Single-Use WebSocket Voice Tickets (`POST /api/v1/sessions/{session_id}/token`)** — Short-lived (`60s` default) in-memory credentials bound to `(user_id, session_id, agent_id)`, consumed exactly once via `{"type": "auth", "ticket": "..."}` within 5 seconds of opening `WS /ws/voice/{session_id}`. Voice tickets cannot access REST endpoints.

> **Limitation:** Voice connection tickets are stored in-memory within the single backend worker process (`VoiceTicketManager`) and do not persist across restarts or sync across multiple workers. Access tokens remain valid until expiration (`15m` default) unless a revocation list is added in a future phase.

### Authentication & API Key Endpoints
- `POST /api/v1/auth/register` — Public registration (disabled by default via `PUBLIC_REGISTRATION_ENABLED=false`; returns `403` unless enabled).
- `POST /api/v1/auth/login` — Email/password login returning JWT access token, refresh token, and setting `HttpOnly` refresh cookie (`COOKIE_SECURE=true` by default; set `COOKIE_SECURE=false` for local HTTP `127.0.0.1` testing).
- `POST /api/v1/auth/refresh` — Rotates refresh tokens from body or cookie and revokes the entire token family upon replay detection.
- `POST /api/v1/auth/logout` — Revokes refresh token family and clears refresh cookie.
- `GET /api/v1/auth/me` — Returns current JWT user profile.
- `POST / GET / DELETE /api/v1/api-keys` — Manage scoped developer API keys (requires JWT user authentication).

### Swagger UI Authentication
Open `/docs`, call `POST /api/v1/auth/login` with your email and password, and copy the returned `access_token`. Click **Authorize**, paste the token into **BearerAuth** (without `Bearer `), and authorize. Swagger adds `Authorization: Bearer <token>` to requests for endpoints marked with a lock. Replace expired tokens by authorizing again.

For developer access, authorize **DeveloperAPIKey** with the raw `omni_...` key; Swagger sends `X-API-Key`. Use one credential at a time: `Authorization` takes precedence over `X-API-Key`. Key scopes, expiry, revocation, and ownership checks still apply. Profile and API key management endpoints require JWT authentication. Login, registration, refresh, logout, root, and liveness remain accessible without an access token; their existing validation still applies. Swagger credentials are not persisted across page reloads, and playground login remains separate.

### Local Administrator Bootstrap & Legacy Agent Assignment
Because public registration defaults to `false` and pre-Phase-4.8 `agents` with `owner_id IS NULL` are never auto-assigned to newly registered users, initialize an administrator and assign legacy agents explicitly via the local CLI:

```powershell
# Generate a strong JWT signing secret first (>= 32 chars)
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"

# Create local administrator account
.\.venv\Scripts\python.exe -m backend.cli create-user --email admin@example.com --name "Admin" --admin

# Inspect admin user UUID and assign pre-Phase-4.8 unowned agents if needed
.\.venv\Scripts\python.exe -m backend.cli assign-legacy-agents --user-id <ADMIN_USER_UUID>
```

### Browser Voice Playground (`GET /playground`)
The playground at `http://127.0.0.1:8000/playground` now includes account sign-in/sign-out:
- Access tokens live exclusively in JavaScript memory (never `localStorage`, and no permanent API keys in frontend JS).
- Session refreshes use the `HttpOnly` cookie on `/api/v1/auth/refresh`.
- WebSocket connections mint a fresh single-use ticket via `POST /api/v1/sessions/{id}/token` and transmit `{"type": "auth", "ticket": "..."}` as the first WebSocket frame.

---

## Phase 4.9 — Reliability, Security Hardening, Load Testing & CI

### Security & Hardening Controls
- **Startup Secret Enforcement:** Server startup fails immediately (`AuthConfigurationError`) if `JWT_SECRET_KEY` is missing, shorter than 32 characters, or uses insecure placeholder text.
- **Standardized Sanitized Error Envelopes & Request Correlation:** Every HTTP response includes `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`. Errors return `{"error": {"code", "message", "request_id"}, "detail": "..."}` without leaking tracebacks, DB credentials, filesystem paths, or prompts.
- **CORS Allowlist:** Configured strictly from `CORS_ALLOWED_ORIGINS` (defaults to `http://127.0.0.1:8000` and `http://localhost:8000`).
- **Bounded In-Memory Rate Limiting:** Sliding-window limits for login (`10/min`), registration (`5/min`), inference (`30/min`), REST (`120/min`), WebSocket handshakes (`20/min`), concurrent WS sessions (`4`), and WS incoming audio frames (`80/s`). Spoofed `X-Forwarded-For` headers are ignored unless `TRUST_PROXY_HEADERS=true`.
- **Runtime Metrics (`GET /api/v1/metrics`):** Authenticated endpoint reporting bounded request counts, HTTP status classes, latency summaries (`avg_ms`, `p95_ms`, `max_ms`), auth failures, rate-limit rejections, active WebSockets, and in-flight inference concurrency.
- **Single-Worker Note:** `VoiceTicketManager`, `InMemoryRateLimiter`, `MetricsCollector`, `SessionLockManager`, and `ModelManager` run in-process; keep Uvicorn configured as a single worker until shared state (e.g. Redis) is introduced.

### Running Tests, Linter, Migrations & Server

```powershell
# 1. Verify database migrations
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic current

# 2. Run linter & mocked automated tests
.\.venv\Scripts\python.exe -m ruff check backend tests load_tests engine
.\.venv\Scripts\python.exe -m pytest tests -v

# 3. Start backend for local HTTP testing (set JWT_SECRET_KEY and COOKIE_SECURE=false in .env)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Load Testing (`load_tests/locustfile.py`)
```powershell
# Example headless Locust API benchmark (against running localhost server)
.\.venv\Scripts\python.exe -m locust -f load_tests/locustfile.py --headless -u 10 -r 5 -t 10s --host http://127.0.0.1:8000
```

### CI Workflow (`.github/workflows/ci.yml`)
Runs on pushes and pull requests to `main`/`master`: installs Python 3.12 dependencies (CPU PyTorch), checks `pip check`, runs `ruff check`, validates SQLite Alembic `upgrade head` -> `downgrade base` -> `upgrade head` on a temporary DB, and runs the full mocked `pytest tests -v` suite without downloading AI weights.

---

## Phase 4 Completion — Optimized Model Profiles, Kokoro ONNX & Vocabulary Hints

### Supported Model Profiles (`GET /api/v1/models`)
| Profile | Default | STT Model (`int8`, CPU `t=4`) | Beam | LLM (`Ollama`, `think=false`) | TTS Runtime | Language Support & Notes |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| **`fast`** | Yes (English) | `base.en` (`workers=1`) | `1` | `qwen3:1.7b` (`ctx=2048`) | **Kokoro ONNX** (`CPUExecutionProvider`, `intra_op=8`) | Lowest latency & memory footprint; English-only STT (`en` required). |
| **`balanced`** | No | `base.en` (`workers=1`) | `1` | `qwen3:1.7b` (`ctx=2048`) | **Kokoro PyTorch** (`torch_threads=8`) | Fast English STT with PyTorch Kokoro runtime fallback; English-only STT. |
| **`high_accuracy`** | No | `small` (`workers=1`) | `3` | `qwen3:1.7b` (`ctx=2048`) | **Kokoro ONNX** (`CPUExecutionProvider`, `intra_op=8`) | Multilingual STT (`en`, `es`, `fr`, `de`, `it`, `pt`, `hi`, `ja`, `ko`, `zh`); Kokoro-82M supports English/select languages and does **not** support complete Hindi voice synthesis. |

- English-only Whisper models (`tiny.en`, `base.en`, `small.en`, `medium.en`) and English-only profiles (`fast`, `balanced`) reject non-English languages (`422 Unprocessable Content`).
- Agents accept optional `vocabulary_hints` (up to `STT_MAX_VOCABULARY_CHARS=240`) passed through Faster Whisper `hotwords` without hardcoding names or altering silence/hallucination filtering.
- `ModelManager` loads only the active configured STT/TTS runtime on demand using bounded single-slot reuse (`MAX_CONCURRENT_INFERENCE=1`) rather than holding alternative models simultaneously in RAM.
- Both `agents` and `sessions` store `model_profile`, `tts_runtime`, `stt_beam_size`, and `vocabulary_hints` (`snapshot_*` on `sessions` keeps ongoing sessions immutable when an agent is edited).

### Kokoro ONNX Asset Setup & Licenses
`kokoro-onnx==0.6.1` expects the ONNX graph and binary voice pack at `TTS_ONNX_MODEL_PATH` (`models/kokoro-onnx/kokoro-v1.0.onnx`) and `TTS_ONNX_VOICES_PATH` (`models/kokoro-onnx/voices-v1.0.bin`):

```powershell
New-Item -ItemType Directory -Force -Path models\kokoro-onnx | Out-Null

# Official Kokoro ONNX v1.0 release assets (~310 MB model + ~27 MB voices)
curl.exe -L -o models\kokoro-onnx\voices-v1.0.bin `
  "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

curl.exe -L -o models\kokoro-onnx\kokoro-v1.0.onnx `
  "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
```

- **Verified local asset checksums (SHA256):**
  - `kokoro-v1.0.onnx` (`325,532,387` bytes): `7D5DF8ECF7D4B1878015A32686053FD0EEBE2BC377234608764CC0EF3636A6C5`
  - `voices-v1.0.bin` (`28,214,398` bytes): `BCA610B8308E8D99F32E6FE4197E7EC01679264EFED0CAC9140FE9C29F1FBF7D`
- **Licensing summary:**
  - `hexgrad/Kokoro-82M` model weights & `kokoro` PyTorch package: **Apache-2.0**
  - `kokoro-onnx` runtime wrapper & `onnxruntime`: **MIT**
  - `phonemizer` / `phonemizer-fork` & `eSpeak NG`: **GPL-3.0**
  - `faster-whisper` & `Qwen3`: **MIT** (`faster-whisper`) / **Apache-2.0** (`Qwen3-1.7B`)
- **PyTorch Fallback:** Set `TTS_RUNTIME=pytorch` in `.env` (or choose `model_profile="balanced"` per agent) to run `engine/tts.py` (`TTSProvider`). Missing ONNX files raise explicit initialization errors (`HTTP 503` / `ModelInitializationError`) rather than silently falling back.


