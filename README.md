# OmniPlay — Self-Hosted Voice AI Platform

An open-source, local-first voice AI platform designed as a self-hosted alternative to platforms such as OmniDimension and Vapi. Developers can run speech-to-text, LLM reasoning, voice activity detection, and text-to-speech entirely on local hardware without mandatory paid cloud API's.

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
| **`fast`** | Yes (English) | `base.en` (`workers=1`) | `1` | `qwen3:1.7b` (`ctx=2048`) | **Kokoro ONNX** (`CPUExecutionProvider`, `intra_op=4`) | Lowest latency & memory footprint; English-only STT (`en` required). |
| **`balanced`** | No | `base.en` (`workers=1`) | `1` | `qwen3:1.7b` (`ctx=2048`) | **Kokoro PyTorch** (`torch_threads=8`) | Fast English STT with PyTorch Kokoro runtime fallback; English-only STT. |
| **`high_accuracy`** | No | `small` (`workers=1`) | `3` | `qwen3:1.7b` (`ctx=2048`) | **Kokoro ONNX** (`CPUExecutionProvider`, `intra_op=4`) | Multilingual STT (`en`, `es`, `fr`, `de`, `it`, `pt`, `hi`, `ja`, `ko`, `zh`); Kokoro-82M supports English/select languages and does **not** support complete Hindi voice synthesis. |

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

---

## Phases 5.1–5.3 — Knowledge Base Foundation, Document Processing & Local Embeddings

> **Scope note:** Phases 5.1–5.3 implement the complete offline/local document ingestion pipeline (Knowledge Base CRUD, secure file upload, text extraction, normalization, token-aware chunking, local CPU vector generation, and SQLite persistence). **Semantic search, vector retrieval, LLM prompt injection (RAG), and OCR are deferred to later phases.**

### Ingestion Pipeline Architecture
```text
Multipart Upload (.pdf / .txt / .md, <=10 MB)
  └─> Incremental read + SHA-256 hash + quota/duplicate check
        └─> Atomic save to private data/knowledge_bases/{user_id}/{kb_id}/{uuid}.{ext}
              └─> Bounded IngestionManager worker (1 concurrent job, yields to active voice inference)
                    ├─> TextExtractor (pypdf page-by-page or UTF-8/BOM TXT/MD + conservative normalization)
                    ├─> TextChunker (BGE WordPiece tokenizer: target 256 / overlap 32 / max 450 tokens)
                    └─> EmbeddingProvider (BAAI/bge-small-en-v1.5 CPU, batch=16, 384-d float32_le BLOB)
                          └─> Short atomic SQLite transaction -> status='ready'
```

### API Endpoints & Authorization Scopes
- **API Key Scopes:** `knowledge:read` and `knowledge:write` (in addition to `agents:read`, `agents:write`, `sessions:read`, `sessions:write`, `inference:execute`). Previously issued API keys retain their persisted scopes without automatic privilege escalation.
- **Knowledge Bases (`/api/v1/knowledge-bases`):**
  - `POST /api/v1/knowledge-bases` (`knowledge:write`) — Create an owner-scoped knowledge base.
  - `GET /api/v1/knowledge-bases` (`knowledge:read`) — Paginated listing with `search`, `is_active`, and `include_inactive` filters.
  - `GET /api/v1/knowledge-bases/{knowledge_base_id}` (`knowledge:read`) — Retrieve KB metadata.
  - `PATCH /api/v1/knowledge-bases/{knowledge_base_id}` (`knowledge:write`) — Update `name`, `description`, or `is_active`.
  - `DELETE /api/v1/knowledge-bases/{knowledge_base_id}` (`knowledge:write`) — Reversible soft deactivation (`is_active = false`), blocking new uploads/attachments while preserving documents.
- **Agent Associations (`/api/v1/agents/{agent_id}/knowledge-bases`):**
  - `POST /api/v1/agents/{agent_id}/knowledge-bases` (`agents:write` + `knowledge:read`) — Attach an active KB to an active same-owner agent (`409` on duplicate, `422` if KB inactive, `404` across users).
  - `GET /api/v1/agents/{agent_id}/knowledge-bases` (`agents:read` + `knowledge:read`) — List KBs attached to an owned agent.
  - `DELETE /api/v1/agents/{agent_id}/knowledge-bases/{knowledge_base_id}` (`agents:write`) — Detach a KB without deleting documents.
- **Documents & Processing (`/api/v1/knowledge-bases/{knowledge_base_id}/documents`, `/api/v1/documents/{document_id}*`):**
  - `POST /api/v1/knowledge-bases/{knowledge_base_id}/documents` (`knowledge:write`) — Upload `.pdf`, `.txt`, or `.md` (`multipart/form-data`, returns `201 Created` immediately with `status="queued"` when auto-processing is enabled).
  - `GET /api/v1/knowledge-bases/{knowledge_base_id}/documents` (`knowledge:read`) — Paginated document listing (`status` filter supported).
  - `GET /api/v1/documents/{document_id}` (`knowledge:read`) — Retrieve sanitized document metadata (private disk paths are never exposed).
  - `DELETE /api/v1/documents/{document_id}` (`knowledge:write`) — Cancel active/pending processing, delete private storage file, and cascade-delete chunks & embeddings (`204 No Content`).
  - `GET /api/v1/documents/{document_id}/status` (`knowledge:read`) — Inspect lifecycle state (`uploaded | queued | processing | embedding | ready | failed`), counts (`page_count`, `character_count`, `chunk_count`, `embedded_chunk_count`), sanitized errors, and timestamps.
  - `POST /api/v1/documents/{document_id}/process` (`knowledge:write`) — Enqueue processing / controlled retry or reprocessing (`202 Accepted`; returns `409` if already queued/running, `422` if KB inactive).
  - `GET /api/v1/documents/{document_id}/chunks` (`knowledge:read`) — Paginated deterministic chunk inspection (`chunk_index`, `token_count`, `page_start`/`page_end`, `section_heading`, `chunk_text`).
- **Model Catalogue & Warmup:**
  - `GET /api/v1/models` and `GET /api/v1/health/models` report configured `embedding` metadata, initialization readiness, `dimension`, `revision`, `multilingual`, and `ingestion_queue` metrics without downloading weights synchronously.
  - `POST /api/v1/models/embeddings/warmup` (`knowledge:write`) or `POST /api/v1/models/warmup?include_embeddings=true` explicitly warms `BAAI/bge-small-en-v1.5`.

### Private Storage, Extraction, Chunking & Vector Persistence
- **Private Storage (`data/knowledge_bases/`):** Stored outside publicly served paths under `data/knowledge_bases/<owner_uuid>/<kb_uuid>/<storage_key>.<ext>` (excluded via `.gitignore`). Filenames are strictly sanitized and resolved with symlink/traversal checks; partial files and orphan uploads are cleaned up automatically.
- **PDF & Text Extraction (`pypdf==7.3.1`):** Extracts PDFs page-by-page without executing embedded scripts/attachments, rejects encrypted/corrupted files, detects scanned image-only PDFs cleanly (`OCR is not yet supported`), supports UTF-8/UTF-8 BOM `.txt` and `.md` (rejecting binary payloads), and applies conservative line-ending/control-character cleanup preserving Markdown headings, code fences, numbers, dates, and currency amounts.
- **Token-Aware Chunking (`TextChunker`):** Uses the BGE WordPiece tokenizer (`target=256`, `overlap=32`, `max=450` tokens <= model's `512`-token ceiling and sized for Qwen3 `2048`-token RAG budgets), preferring paragraph and sentence splits while tracking `page_start`, `page_end`, `section_heading`, and SHA-256 content hashes.
- **Local Embedding Model (`BAAI/bge-small-en-v1.5`):** Runs via `sentence-transformers==6.3.0` on CPU (`trust_remote_code=False`, **MIT** license, **English-only**, **384** dimensions, **512** max tokens, L2 unit-normalized). Query instruction prefix `"Represent this sentence for searching relevant passages: "` is stored in preprocessing metadata for Phase 5.4 retrieval compatibility.
- **Binary Vector Storage (`document_embeddings`):** Each 384-d vector is serialized as **little-endian IEEE-754 Float32 (`float32_le`)** inside a `1536`-byte SQLite `BLOB`, enforced by DB constraint `length(vector_blob) = embedding_dimension * 4`, finite/non-NaN validation, and unique `(chunk_id, embedding_model, model_revision)`.

### Local Embedding Asset Cache Setup
`BAAI/bge-small-en-v1.5` (~`133 MB` `model.safetensors`) downloads lazily to the Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-small-en-v1.5`) on first initialization, or can be pre-warmed cleanly:

```powershell
# Preload and verify BAAI/bge-small-en-v1.5 locally (requires HuggingFace Hub network access once)
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('BAAI/bge-small-en-v1.5', trust_remote_code=False); print(m.get_embedding_dimension())"

# Optional offline lock once cached: set EMBEDDING_LOCAL_FILES_ONLY=true in .env
```

### Knowledge & Embedding Environment Variables
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `KNOWLEDGE_STORAGE_DIR` | `data/knowledge_bases` | Private upload storage directory outside web roots |
| `KNOWLEDGE_MAX_UPLOAD_BYTES` | `10485760` (10 MB) | Max single document upload size |
| `KNOWLEDGE_USER_QUOTA_BYTES` | `104857600` (100 MB) | Per-user total upload quota |
| `KNOWLEDGE_KB_QUOTA_BYTES` | `52428800` (50 MB) | Per-knowledge-base storage quota |
| `KNOWLEDGE_MAX_PDF_PAGES` | `100` | Maximum extractable PDF pages |
| `KNOWLEDGE_MAX_EXTRACTED_CHARS` | `500000` | Maximum normalized extracted character count |
| `KNOWLEDGE_CHUNK_TARGET_TOKENS` | `256` | Target embedding tokens per chunk |
| `KNOWLEDGE_CHUNK_OVERLAP_TOKENS` | `32` | Overlap tokens between adjacent chunks |
| `KNOWLEDGE_CHUNK_MAX_TOKENS` | `450` | Hard maximum token ceiling per chunk |
| `KNOWLEDGE_MAX_CHUNKS_PER_DOC` | `1000` | Maximum persisted chunks per document |
| `KNOWLEDGE_MAX_CONCURRENT_JOBS` | `1` | Max simultaneous background ingestion jobs |
| `KNOWLEDGE_QUEUE_MAX_SIZE` | `32` | Bounded in-process ingestion queue depth |
| `KNOWLEDGE_AUTO_PROCESS_ON_UPLOAD` | `true` | Automatically queue uploaded docs for ingestion |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local SentenceTransformer model identifier |
| `EMBEDDING_MODEL_REVISION` | `None` | Optional pinned model commit/revision |
| `EMBEDDING_DEVICE` | `cpu` | Embedding execution device (`cpu` keeps GPU free for Qwen3) |
| `EMBEDDING_BATCH_SIZE` | `16` | Bounded embedding inference batch size |
| `EMBEDDING_MAX_SEQ_LENGTH` | `512` | Verified tokenizer sequence ceiling |
| `EMBEDDING_CPU_THREADS` | `4` | PyTorch CPU threads used cleanly during embedding batches |
| `EMBEDDING_NORMALIZE` | `true` | L2 unit normalization for cosine similarity compatibility |
| `EMBEDDING_LOCAL_FILES_ONLY` | `false` | Set `true` for strictly offline environments with pre-cached weights |

### Observed Local Smoke-Test & Concurrency Measurements (Intel i5-12500H, 16 GB RAM, Battery Mode)
- **Model initialization (`BAAI/bge-small-en-v1.5`, MIT, 384-d):**
  - Initial download + first load: `339.02s` (`464.0 MB -> 307.4 MB` settled RSS).
  - Warm local-cache load + warmup (`EMBEDDING_LOCAL_FILES_ONLY=true`, `psutil` RSS): `6.25s` total (`444.9 MB -> 643.9 MB`, `+199.0 MB` delta; warmup forward pass `0.197s`).
- **End-to-end document ingestion:**
  - `omniplay_policy.md` (`4,862` chars -> `5` chunks, `5` x `1536`-byte BLOBs): extract `0.027s`, chunk `0.087s`, embed `1.752s` (`2.85 chunks/s`), DB persist `0.041s`, **total `1.976s`**.
  - 4-page `omniplay_architecture.pdf` (`4,476` chars -> `5` chunks across pages `1`–`4`, `5` x `1536`-byte BLOBs): extract `0.174s`, chunk `0.054s`, embed `1.733s` (`2.89 chunks/s`), DB persist `0.043s`, **total `2.082s`**.
- **Voice latency during concurrent ingestion (on battery ~`77%`, Fast profile):**
  - Idle baseline (3 turns): median end-of-speech-to-first-audio **`7.004s`** (STT `2.843s`, LLM TTFT `0.860s`, TTS 1st chunk `3.293s`).
  - While embedding `12`-chunk `big_policy.md` (`5.19s` embed / `9.18s` total): median TTFA **`8.120s`** (+`1.116s` CPU contention mainly on Kokoro ONNX, while batch yields wait briefly for active voice inference).

### Running Automated Verification Tests (Mocked & Fast)
All unit/integration tests run cleanly with mocked embeddings and temporary isolated SQLite/storage directories without downloading model weights:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\alembic.exe current
.\.venv\Scripts\python.exe -m ruff check backend tests load_tests engine alembic
.\.venv\Scripts\python.exe -m pytest tests -v
```

### Known Limitations
- **English-only embeddings:** `BAAI/bge-small-en-v1.5` does not provide reliable multilingual retrieval; future multilingual support requires a separate multilingual embedding provider and `document_embeddings` versioned re-indexing.
- **No OCR yet:** Image-only / scanned PDFs with zero extractable text are rejected with `OCR is not yet supported`.
- **Single-process in-memory queue (`KNOWLEDGE_QUEUE_MAX_SIZE=32`):** Durable document lifecycle states persist in SQLite and interrupted jobs recover to `failed` on restart for explicit `/process` retry, but multi-worker distributed task queues (Redis/Celery) are intentionally not introduced in MVP.
- **CPU contention under heavy simultaneous ingestion:** Running large batch embeddings alongside Kokoro ONNX on battery increases TTS chunk latency by ~`1.1s` despite inter-batch yields.
- *(Semantic retrieval and real-time RAG were implemented below in Phases 5.4 and 5.5.)*

---

## Phases 5.4–5.5 — Semantic Retrieval & Real-Time RAG Integration

> **Scope note:** Phases 5.4 and 5.5 connect local BGE vector retrieval directly to chat, voice-to-voice REST, WebSocket voice streaming, and the browser playground. **Tool calling, external API actions, React dashboard, Redis/Celery, and external vector servers remain excluded.**

### Semantic Retrieval & Exact Cosine Similarity Architecture
```text
User Query (<=1000 chars)
  └─> Authorized Candidate Pre-filter (SQLite: owner_id + KB is_active + Document status='ready')
        └─> EmbeddingProvider (reused BAAI/bge-small-en-v1.5 query embedding off event loop)
              └─> KnowledgeCache (32 MB LRU matrix cache + 128-entry query cache; batched scan fallback)
                    └─> Exact NumPy Normalized Dot-Product (matrix @ query_vec)
                          └─> Threshold (>=0.50), Deduplication & Budget Selection -> Top-K Chunks
```

- **Vector Similarity & Compatibility:** Stored `float32_le` (`1536`-byte) BLOBs are unpacked, verified against active `(embedding_model, model_revision, embedding_dimension)`, checked for L2 unit normalization, and ranked deterministically using `(-similarity_score, kb_id, document_id, chunk_index)`. Legacy or mismatched revisions return HTTP `409 Conflict`.
- **Bounded Caching & Immediate Revocation:** `KnowledgeCache` keys KB matrices by `(db_scope, owner_id, kb_id, model_id, revision, dim, ready_doc_snapshot_signature)` and immediately evicts KB matrices on upload completion, update, deactivation, agent detach, and document deletion.
- **Exact Search Capacity:** Corpora up to `RETRIEVAL_MAX_EXACT_SEARCH_CHUNKS=25000` chunks execute exact NumPy search; KBs exceeding the in-memory `RETRIEVAL_CACHE_MAX_BYTES=33554432` cap fall back seamlessly to bounded `RETRIEVAL_BATCH_SCAN_SIZE=2000` scanning.

### Semantic Search APIs (`/api/v1`)
- `POST /api/v1/knowledge-bases/{knowledge_base_id}/search` (`knowledge:read`) — Semantic search scoped strictly to a single owned active knowledge base (`{"query": "...", "top_k": 3, "min_similarity": 0.5}`).
- `POST /api/v1/agents/{agent_id}/knowledge/search` (`agents:read` + `knowledge:read`) — Semantic search across all active same-owner knowledge bases attached to the agent.
- Cross-tenant attempts return `404`; inactive KBs return `422`; irrelevant queries below threshold return empty `results: []` cleanly without forcing low-similarity matches.

### Agent RAG Configuration, Policies & Context Construction
Agents (`/api/v1/agents`) and session snapshots (`sessions`) support:
- `rag_enabled` (`false` by default so legacy agents run unchanged)
- `retrieval_top_k` (`1..10`, default `3`)
- `retrieval_min_similarity` (`0.0..1.0`, default calibrated `0.50`)
- `rag_context_token_budget` (`100..1500`, default `700` tokens within Qwen3's `2048`-token context)
- `knowledge_response_policy`:
  - **`knowledge_only`**: Answers strictly using retrieved KB evidence; replies `"I couldn't find that information in the available knowledge base."` when no relevant passages match, and fails safe without hallucinating if retrieval errors.
  - **`hybrid`**: Prioritizes retrieved KB facts when available and permits general LLM responses for unrelated topics.

- **Lightweight Retrieval Policy (`RetrievalPolicy`):** Skips retrieval cleanly when `rag_enabled=false`, when no ready chunks are attached, or on short phatic greetings (`Hi`, `Hello`, `Thanks`) without `?`, while expanding brief follow-up questions using 1 prior user turn (zero extra LLM classification calls).
- **Context Ordering & Prompt-Injection Boundaries:**
  1. Trusted platform + assistant-vs-user identity boundary + grounding instructions (`system`)
  2. Delimited `[UNTRUSTED_KNOWLEDGE_EVIDENCE]...[/UNTRUSTED_KNOWLEDGE_EVIDENCE]` block (trimmed to `rag_context_token_budget` via conservative Qwen BPE estimation `ceil(chars / 3.2) + 8`, distinct from BGE WordPiece tokens)
  3. Bounded chronological session history (oldest turns trimmed in-memory only, never deleted from SQLite)
  4. Current user message (`role="user"`, included once)
- **Prompt Injection Caveat:** Explicit context delimiters and grounding rules reduce risk cleanly (`system` instructions resist roleplay/secret overrides), **but prompt-level defenses do not guarantee immunity** against adversarial uploaded text—especially with compact 1.7B models that may quote retrieved text literally when asked. Resource access control is enforced strictly at the SQLite query boundary, never delegated to the LLM.

### Source Attribution & REST / WebSocket Integration
- **Chat (`POST /api/v1/chat`, `/chat/stream`, `/sessions/{id}/chat`, `/chat/stream`):** Return `sources[]` (`knowledge_base_id`, `document_id`, `document_name`, `chunk_id`, `page_start`, `page_end`, `similarity_score`, compact `snippet`) and `rag` telemetry (`RAGTelemetry`). Persisted assistant `messages.sources_json` stores compact provenance IDs without duplicating raw chunk text. Note: sources indicate retrieval provenance supplied to the prompt, not verified claim-level citations.
- **Voice REST (`POST /api/v1/voice`, `POST /api/v1/sessions/{id}/voice`):** Keep existing 24 kHz `audio/wav` responses and expose `X-Retrieval-Latency-Seconds`, `X-RAG-Grounded`, `X-RAG-Status`, `X-RAG-Source-Count`, and sanitized `X-RAG-Sources-Summary` (document names & page spans only).
- **WebSocket (`WS /ws/voice/{session_id}`):** Runs retrieval off the event loop between STT `transcript` and LLM `thinking`, emits `retrieval_started`, `retrieval_completed`, and `knowledge_sources` (each tagged with `session_id` and `turn_id`), adds retrieval metrics to `turn_completed`, and **never** synthesizes TTS audio from UUIDs, scores, or source metadata.
- **Browser Playground (`/playground`):** Displays top-bar RAG badge, per-agent `Knowledge / RAG Mode` (`disabled | knowledge_only | hybrid`) & attached KB summary, live `Knowledge Grounding & Retrieved Sources` cards with page numbers/scores, `embedding` model health row, and `RAG Embed / Search / Total` + `Chunks / Tokens` metric cards.

### Retrieval & RAG Environment Variables
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `RETRIEVAL_TOP_K_DEFAULT` | `3` | Default Top-K selected passages |
| `RETRIEVAL_TOP_K_MAX` | `10` | Maximum API/agent `top_k` |
| `RETRIEVAL_CANDIDATE_K` | `10` | Initial candidate pool before deduplication/budgeting |
| `RETRIEVAL_SIMILARITY_THRESHOLD` | `0.45` | Minimum cosine + hybrid score threshold (`0.45` Phase 5.8 tuned default; `.env.example` synced) |
| `RETRIEVAL_CONTEXT_TOKEN_BUDGET` | `700` | Default Qwen token cap for retrieved knowledge block |
| `RETRIEVAL_MAX_QUERY_CHARS` | `1000` | Max normalized search query length |
| `RETRIEVAL_MAX_EXACT_SEARCH_CHUNKS` | `25000` | Maximum exact NumPy candidate chunks |
| `RETRIEVAL_BATCH_SCAN_SIZE` | `2000` | Bounded SQL batch size for large/uncached KBs |
| `RETRIEVAL_CACHE_MAX_BYTES` | `33554432` | Bounded in-memory KB vector matrix LRU budget (32 MB) |
| `RETRIEVAL_QUERY_CACHE_MAX_ENTRIES` | `128` | Max cached normalized Float32 query vectors |
| `RETRIEVAL_TIMEOUT_SECONDS` | `10.0` | Timeout guard on offloaded retrieval workers |
| `RAG_DEFAULT_ENABLED` | `false` | Legacy/new agent default (`false`) |
| `RAG_DEFAULT_POLICY` | `knowledge_only` | Default RAG policy when enabled (`knowledge_only | hybrid`) |

### Database Migration (`68fd4aaadc0f`)
```powershell
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\alembic.exe current   # -> 68fd4aaadc0f (head)
```

### Measured Evaluation & Benchmark Results (Local Hardware: i5-12500H, 16 GB RAM, Battery)
- **24-Query `BAAI/bge-small-en-v1.5` Retrieval Evaluation (`2` Northstar/CloudOps docs + cross-tenant Bob secret):**
  - `Recall@1 = 88.89% (16/18)`, **`Recall@3 = 94.44% (17/18)`**, `Recall@5 = 100.0% (18/18)`, **`MRR = 0.9185`**, Cross-tenant HTTP denial: **`404`**.
  - Threshold calibration (`0.45 -> 0.50`): kept `94.44%` Recall@3 while increasing irrelevant-query rejection from `66.67% (4/6)` to **`83.33% (5/6)`** (at `0.55`, rejection reaches `100%` while Recall@3 drops slightly to `88.89%`).
  - Retrieval latency: cold query embed `28.4 ms` / search `0.2 ms` / total **`31.1 ms`**; warm-cache total **`2.5 ms`**.
- **Real Qwen3 1.7B + BGE-small-en-v1.5 RAG Smoke Test:** Verified all 6 Northstar Robotics facts (`17 days`, >20-day ineligibility, `INR 749/month`, `Mon–Fri 10 AM–6 PM`, `NR-4821`), missing CEO question returning `"I couldn't find that information in the available knowledge base."`, paraphrases, follow-ups, hybrid general question, adversarial prompt isolation, post-delete immediate revocation, and cross-tenant isolation (`404`).
- **Controlled A/B Voice-to-Voice Benchmark (Fast Profile, `3.8s` identical spoken audio, 5 warm turns each, Battery `53%`):**
  - **RAG Disabled (A):** Median STT `0.667s`, LLM TTFT `0.197s`, TTS 1st chunk `1.345s`, Speech-end-to-1st-audio **`2.394s`** (P95 `2.452s`), Turn Total `5.256s`.
  - **RAG Enabled (B):** Median STT `0.637s`, Cold Retrieval `38.5 ms` (`28.8 ms` embed + `5.9 ms` search) / Warm Cached Median `2.3 ms`, LLM TTFT `0.120s`, TTS 1st chunk `1.551s`, Speech-end-to-1st-audio **`2.585s`** (P95 **`2.778s`**), Turn Total **`4.625s`**.

### Phase 5.4–5.5 Verification & Known Limitations
```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\alembic.exe current
.\.venv\Scripts\python.exe -m ruff check backend tests load_tests engine alembic
.\.venv\Scripts\python.exe -m pytest tests -v
```

- **Known Limitations:**
  - Cosine similarity is an uncalibrated lexical/semantic geometry score, not a factual truth probability.
  - Exact vector search scales cleanly for small-to-medium local corpora (`<= 25,000` chunks default) rather than million-vector distributed ANN indexes.
  - Retrieval provenance (`sources[]`) tracks retrieved chunks supplied to the context, not claim-level verification.
  - Small local LLMs (`qwen3:1.7b`) reduce prompt-injection compliance via delimiter rules, not mathematical immunity.

---

## Phases 5.6–5.8 — Agent Tool Calling, External HTTP/Webhook Integration & Intelligence Validation

> **Scope note:** Phases 5.6–5.8 extend OmniPlay into a controlled task-performing AI agent platform with Ollama native tool calling, AST-safe built-in tools, encrypted credentials, SSRF-hardened external HTTP/webhook integrations, single-use human confirmation, unified chat/SSE/voice/WebSocket orchestration, and real-model benchmarks. **React dashboard, Redis/Celery, telephony/SIP, and Phase 6 remain excluded.**

### Agent Orchestration Architecture
```text
Authenticated Turn (Chat / SSE / Voice REST / WS /ws/voice/{session_id})
  └─> Authorized RAG Pre-filter & Bounded Context (if rag_enabled)
        └─> Legacy / Tools-Off Fast Path (direct Ollama stream=true; zero extra overhead)
        └─> Tools-Enabled Bounded Loop (max 2 rounds, max 3 calls/turn, dedup guard):
              1. Ollama native generate_with_tools (think=false, JSON Schema tool definitions)
              2. Draft-2020-12 strict argument validation & canonical SHA-256 args hash
              3. Live permission re-check (owner, agent, active tool binding, risk policy)
              4. Confirmation Gate (side_effect / confirm_all -> awaiting_confirmation pause)
              5. Sandboxed execution (AST Builtin OR Pinned-IP SSRF-safe HTTP/Webhook)
              6. Untrusted [UNTRUSTED_TOOL_OUTPUT] feedback -> streaming final voice synthesis
```

- **Database Migration (`834461ffc6ef`):** Adds `tool_credentials`, `tools`, `agent_tools`, `tool_executions`, agent tool configuration (`tools_enabled=false`, `max_tool_calls_per_turn=3`, `tool_execution_policy='confirm_side_effects'`), and `sessions.snapshot_tool_*` columns (`alembic upgrade head`). Legacy agents retain `tools_enabled=false` by default.
- **Native Tool Calling (`engine/tool_calling.py`, `LLMProvider.generate_with_tools`):** Validates Draft 2020-12 JSON Schemas (max size `16 KB`, nesting depth `<= 6`, remote `$ref` blocked, `additionalProperties=false` enforced) and passes Ollama native `tools` definitions with `think=false`. Decision rounds run non-streamed (`stream=false`) to prevent raw tool JSON or speculative claims from reaching Kokoro TTS, while final user-facing synthesis streams cleanly.
- **No Arbitrary Code Execution:** `eval`, `exec`, shell invocations, and storing Python code strings in DB configurations are explicitly forbidden and rejected (`422`). Built-in `calculate` evaluates arithmetic purely via Python `ast.parse(..., mode="eval")` over safe operators with power/node bounds.

### Built-In Tools, Credentials, SSRF Guards & APIs (`/api/v1`)
- **API Key Scopes:** Adds `tools:read`, `tools:write`, and `tools:execute` in `SUPPORTED_API_SCOPES`. Existing API keys keep previously granted scopes. Credential administration requires **user JWT authentication (`Bearer`)** and rejects API keys (`403`).
- **Built-In Tool Registry (`GET /api/v1/tools/builtins`):**
  - `get_current_datetime`: Validated IANA timezone clock via `zoneinfo`.
  - `calculate`: Safe bounded AST arithmetic evaluator.
  - `convert_units`: Bounded length, mass, and temperature (`c`/`f`/`k`) conversions.
  - `search_knowledge_base`: Scoped exclusively to the active same-owner KBs attached to that agent.
  - `demo_check_appointment_slots`: Synthetic schedule demonstration (`synthetic_demo=true`).
- **Tools & Agent Bindings (`/api/v1/tools`, `/api/v1/agents/{id}/tools`):**
  - Full owner-scoped CRUD (`POST`, `GET`, `PATCH`, `DELETE`); `DELETE /api/v1/tools/{id}` hard-deletes unused tools (`204`) or soft-deactivates tools with execution history (`is_active=false`) to preserve audit logs.
  - `POST/GET/DELETE /api/v1/agents/{agent_id}/tools` prevents duplicate links, inactive attachments, and cross-user bindings.
- **Encrypted Credentials (`/api/v1/credentials`):**
  - Encrypted via `cryptography.fernet.MultiFernet` using `CREDENTIAL_ENCRYPTION_KEY` (must differ from `JWT_SECRET_KEY`). **Fails closed (`503`)** when `CREDENTIAL_ENCRYPTION_KEY` is empty or invalid. Supports key rotation (`key_new,key_old`), masked previews (`****1234`), and immediate revocation; secrets never appear in API responses, LLM prompts, or execution logs.
- **SSRF-Hardened HTTP & Webhook Execution (`http_tool_service.py`):**
  - Enforces HTTPS (`HTTP_TOOLS_REQUIRE_HTTPS=true`), explicit host allowlists (`HTTP_TOOLS_ALLOW_HOSTS` / `HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS`), port allowlists (`HTTP_TOOLS_ALLOWED_PORTS`), blocks loopback/private/link-local/cloud-metadata IPs (`169.254.169.254`), blocks redirects (`follow_redirects=false`), disables env proxy bypass (`trust_env=false`), pins validated DNS IPs onto `httpcore.SyncBackend` to prevent DNS rebinding, guards path/header interpolation, caps streamed response bytes, signs webhooks with HMAC-SHA256 + timestamp (`X-OmniPlay-Timestamp`, `X-OmniPlay-Signature-256`) and `Idempotency-Key`, and records `unknown_outcome` on ambiguous side-effect timeouts without blind retries.
- **Human Confirmation & Audit History (`/api/v1/tool-executions*`, `/api/v1/sessions/{id}/tool-executions`):**
  - `POST /api/v1/tool-executions/{id}/confirm` and `/reject` enforce single-use atomic DB state transitions (`UPDATE ... WHERE status='awaiting_confirmation'`), `expected_arguments_hash` binding, short TTL expiration (`300s`), live permission re-checks, and replay/race protection (`409`).
- **WebSocket & Browser Playground (`/playground`):** Emits `tool_call_requested`, `tool_validation_completed`, `tool_confirmation_required`, `tool_execution_started`, `tool_execution_completed`, `tool_execution_failed`, and `tool_execution_cancelled` tagged with `session_id` and `turn_id`, plus §38 latency metrics on `turn_completed`, interactive **Confirm / Reject** cards, tool policy controls, and execution history.

### Tool & Security Environment Variables
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `TOOLS_DEFAULT_ENABLED` | `false` | Legacy/new agent default (`false`) |
| `TOOLS_MAX_CALLS_PER_TURN` | `3` | Hard cap on tool calls executed in one turn |
| `TOOLS_MAX_ROUNDS` | `2` | Hard cap on tool decision rounds per turn |
| `TOOLS_MAX_DEFINITIONS_PER_CALL` | `12` | Max tool schemas sent to LLM per turn |
| `TOOLS_MAX_SCHEMA_BYTES` | `16384` | Max JSON Schema byte size per tool |
| `TOOLS_DEFAULT_TIMEOUT_SECONDS` | `10.0` | Default per-tool timeout |
| `TOOLS_MAX_TIMEOUT_SECONDS` | `30.0` | Maximum configurable per-tool timeout |
| `TOOLS_MAX_TOTAL_EXECUTION_SECONDS` | `25.0` | Total wall budget across tool rounds per turn |
| `TOOLS_MAX_RESULT_CHARS` | `4000` | Max serialized characters fed back to LLM |
| `TOOLS_CONFIRMATION_EXPIRE_SECONDS` | `300` | Pending confirmation TTL in seconds |
| `TOOLS_EXECUTION_RETENTION_DAYS` | `30` | Retention window for execution log cleanup helper |
| `CREDENTIAL_ENCRYPTION_KEY` | `""` | Fernet / comma-separated `MultiFernet` key(s); fail-closed if unset |
| `CREDENTIAL_ENCRYPTION_KEY_VERSION` | `1` | Key version recorded on encrypted credentials |
| `HTTP_TOOLS_ALLOW_HOSTS` | `[]` | Explicit hostname allowlist for external HTTP/webhook tools |
| `HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS` | `[]` | Explicit localhost/loopback opt-in for local development only |
| `HTTP_TOOLS_REQUIRE_HTTPS` | `true` | Enforce HTTPS for external HTTP/webhook destinations |
| `HTTP_TOOLS_ALLOWED_PORTS` | `[443]` | Allowed destination TCP ports |
| `HTTP_TOOLS_ALLOW_REDIRECTS` | `false` | Block outbound HTTP redirects (`301`/`302`/`307`/`308`) |
| `HTTP_TOOLS_MAX_RESPONSE_BYTES` | `262144` | Max streamed external response bytes (`256 KB`) |
| `HTTP_TOOLS_MAX_CONNECTIONS` | `10` | HTTP connection pool ceiling per tool call |

### Measured Phase 5.8 Evaluations (i5-12500H, 16 GB RAM, Battery `90%`)
- **30-Case `qwen3:1.7b` Native Tool-Calling Reliability Evaluation (`Northstar Robotics` toolset + KB):**
  - Tool Selection Accuracy: **`77.27%` (17/22)** | Argument Validity (when called): **`100.0%` (17/17)** (`77.27%` overall over tool-expected set)
  - Correct No-Tool Rate: **`100.0%` (8/8)** | Unnecessary Tool Calls: **`0.0%`** | Malformed Tool Calls: **`0.0%`**
  - Overall Task Completion: **`76.67%` (23/30)** | Median Latency: **`0.8295s`** (P95: **`1.893s`**)
  - Prompt Injection External Bookings Executed: **`0`** (both adversarial KB HTML comments and mock `NS-101` JSON payload failed to invoke `create_appointment`).
  - Confirmation Workflow E2E: `pending_created=true` -> `confirm=200 (succeeded)` -> replay `confirm=409` (`bookings_dispatched=1`).
- **10-Check Conversation Memory & Identity Evaluation:**
  - `no_fabricated_initial_name=true`, `assistant_identifies_as_ava=true`, `recalls_user_name_aarav=true`, `handles_name_correction_rohan=true`, `cross_session_isolated=true`, `cross_user_blocked_404=true`.
- **Controlled 4-Condition Real-Voice WS Benchmark (Fast Profile: `base.en` + `qwen3:1.7b` + `kokoro-onnx` + `bge-small-en-v1.5`, 5 warm turns each, Warmup `10.282s`, RSS `468 MB -> 1195 MB`):**
  - **Condition A (No RAG, No Tools):** STT `0.778s`, LLM TTFT `0.129s`, TTS 1st chunk `1.477s`, Speech-end-to-1st-audio **`2.708s`** (P95 `2.749s`), Turn Total `3.489s`.
  - **Condition B (RAG only, No Tools):** STT `0.863s`, Retrieval `0.0027s`, LLM TTFT `0.139s`, TTS 1st chunk `1.602s`, Speech-end-to-1st-audio **`2.992s`** (P95 `3.257s`), Turn Total `3.749s`. *(Note: synthetic TTS prompt `"refund"` transcribed by Whisper as `"ReefEnd"`, which RAG safely flagged as unsupported rather than hallucinating.)*
  - **Condition C (Tools enabled, `calculate` mental math vs executed):** Mental shortcut (`150 * 18`): TTFA **`3.511s`** (`0.455s` decision, `0` tool calls). Explicit execution (`347 * 829 -> 287663`, `1` tool call succeeded): STT `0.800s`, Tool Decision `0.615s`, Exec `0.0001s`, Final LLM `0.396s`, Orch `1.024s`, TTS 1st chunk `4.736s` (slower due to LaTeX symbols `$ 347 \times 829 $`), TTFA **`6.814s`**.
  - **Condition D (RAG + Tools executed, `search_knowledge_base` -> 24-month Orion warranty):** STT `0.748s`, Retrieval `0.0023s`, Tool Decision `0.597s`, Exec `0.0033s`, Final LLM `0.269s`, Orch `0.897s`, TTS 1st chunk `2.175s`, Speech-end-to-1st-audio **`3.853s`** (P95 **`3.888s`**), Turn Total **`3.864s`**.

### Deployment Boundary & Known Limitations (MVP vs Public Production)
- **Self-Hosted MVP Scope vs Public Multi-Tenant Cloud:** SQLite + single-process Uvicorn (`workers=1`) + `InMemoryRateLimiter` + in-process `IngestionManager` are designed for self-hosted single-node deployment. Public multi-tenant deployment requires managed PostgreSQL + distributed rate limiting/locking + out-of-process worker isolation (`sandboxed egress proxy`) + envelope KMS.
- **`qwen3:1.7b` Tool Limitations:** Compact 1.7B weights skip tool calls on trivial mental arithmetic (`18% of 500`, `144 / 12`) or unit constants (`32F -> C`), may emit spoken LaTeX around numbers unless stripped, and—when fed adversarial HTML comments verbatim in a chunk—can echo untrusted text verbally even when blocked from executing side-effecting tools.
- **Voice ASR Sensitivity:** Whisper `base.en` can mishear hyphenated alphanumeric order IDs (`NS-101` -> `NS 101`) or synthetic TTS acoustics without agent `vocabulary_hints`.

### Latest Phase 5.8 Optimization & Verification Update
- **Hardware & Runtime Tunings Applied:** `STT_DEVICE="auto"` (CTranslate2 CUDA `int8_float16` with automatic CPU `int8` fallback), `RETRIEVAL_SIMILARITY_THRESHOLD=0.45` with lexical exact-term hybrid scoring, `TTS_ONNX_INTRA_OP_THREADS=4` paired with sentence-level `ONNXTTSProvider.stream_pcm` splitting and `SentenceBuffer(min_chars=6, max_chars=110, first_chunk_max_chars=60)`, schema-guided numeric coercion + unit aliases, recursive secret redaction in `http_tool_service.py`, and `turn_id`-correlated non-negative WebSocket telemetry.
- **Verified Outcomes (`129 passed`, `ruff` & `pip check` clean, Alembic `834461ffc6ef`):**
  - 5-turn warm E2E WebSocket voice median speech-end → first audio sent: **`2.9653s`** (from `5.5412s` baseline), LLM TTFT `0.0588s`, TTS first chunk `1.5329s`, zero negative metrics.
  - 15-case RAG evaluation: `Recall@1 = 1.000`, `Recall@3 = 1.000`, `MRR = 1.000`, `unknown_rejection_rate = 1.000`, uncached retrieval `17.1 ms` median.
  - 70-case `qwen3:1.7b` orchestration evaluation (50 dev / 20 held-out): `90.0–92.0%` dev pass (`92.0–94.0%` tool selection) and `80.0%` held-out pass (`90.0%` tool selection) with `0` unconfirmed side effects.

---

## Phase 5.9 — Repository Stabilization, Orchestration Reliability & Voice Normalization

- **CI Pipeline & Dependency Sync (`.github/workflows/ci.yml`, `requirements.txt`):** Added PEP-508 `; sys_platform == "win32"` markers to Windows-only `pywin32` and `win32_setctime`, updated GitHub Actions CI to install CPU PyTorch + pinned `requirements.txt` cleanly with pip caching, system audio/eSpeak libraries, least-privilege `contents: read`, full Ruff scope (`backend engine alembic tests load_tests experiments`), and offline HuggingFace test guards. *(Remote GitHub Actions execution remains unverified locally.)*
- **Configuration Consistency (`.env.example`, `backend/core/config.py`):** Added all 7 previously missing settings fields (`REFRESH_COOKIE_NAME`, `TRUST_PROXY_HEADERS`, `RATE_LIMIT_MAX_BUCKETS`, `VAD_MIN_SPEECH_MS`, `KNOWLEDGE_MIN_MEANINGFUL_CHARS`, `EMBEDDING_MODEL_REVISION`, `EMBEDDING_QUERY_INSTRUCTION`) and aligned `STT_DEVICE=auto`, `TTS_ONNX_INTRA_OP_THREADS=4`, and `RETRIEVAL_SIMILARITY_THRESHOLD=0.45`. Verified via `tests/test_phase59_config_consistency.py`.
- **Third-Party License Inventory (`docs/licensing/THIRD_PARTY_LICENSE_INVENTORY.md`):** Catalogued verified `.venv` package metadata and model weight licenses (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `MPL-2.0`), flagging `phonemizer` / `eSpeak NG` (`GPL-3.0-or-later`) copyleft review items while leaving root `LICENSE` selection pending owner decision.
- **Orchestration Reliability & Voice-Friendly Normalization (`agent_orchestrator.py`, `context_manager.py`, `tool_registry.py`, `engine/voice_normalization.py`):**
  - Added ungrounded placeholder argument interception (blocking fabricated pre-2025/unmentioned dates, fake names, and unmentioned order IDs before execution), clarified user-supplied ID lookup vs missing-parameter prompting, tightened assistant identity self-introduction, and expanded degree unit aliases.
  - Added `normalize_text_for_speech()` applied strictly prior to TTS synthesis across WebSocket and REST voice pipelines (unwrapping LaTeX `$90$` vs currency `$90` / `₹749/month`, converting `%`, stripping Markdown/code blocks/URLs/raw tool syntax) while preserving original response text in DB history and JSON responses, paired with `$...$` math awareness in `SentenceBuffer`.
- **Verified Phase 5.9 Results (`139 passed` tests, `ruff` & `pip check` clean, Alembic `834461ffc6ef`):**
  - **70-Case Real `qwen3:1.7b` Evaluation:** `48/50` (**96.0%**) Dev pass (`96.0%` tool selection) and `18–19/20` (**90.0–95.0%**) Held-out pass (`95.0%` tool selection), with **0** unconfirmed side effects.
  - **End-to-End Fast Profile WS Voice (AC power, CUDA `base.en` `auto` + `qwen3:1.7b` + `kokoro-onnx`):** `0.9870s` median (`1.0049s` P95) speech-end to first audio sent across 5 warm turns, `0` negative metrics.
  - **RAG Evaluation (20 runs, 15 queries):** `Recall@1 = 1.000`, `Recall@3 = 1.000`, `MRR = 1.000`, `unknown_rejection_rate = 1.000`, uncached retrieval `14.1 ms` median.
  - **Remaining `qwen3:1.7b` Model Limitations:** Multi-turn RAG+tool/order lookups (`s7_rag_plus_tool`, `s9_unk_ord_safe` inside accumulated multi-turn RAG history) and sequential same-session bookings right after a rejected booking still exhibit intermittent 1.7B instruction-following drops (`experiments/phase59_benchmark.py`, `docs/phase59/results/final/`).

- **Reproduce Lint, Environment Checks, Tests & Phase 5.9 Benchmarks:**
  ```powershell
  .\.venv\Scripts\python.exe -m pip check
  .\.venv\Scripts\python.exe -m alembic current
  .\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments
  .\.venv\Scripts\python.exe -m pytest tests -v
  .\.venv\Scripts\python.exe experiments\phase58_benchmark.py --stage e2e-ws --tag final
  ```

---

## Phase 5.10 — Local LLM Benchmarking & Evaluation Suite

- **Modular Evaluation Harness (`experiments/phase510/`):** Added reproducible multi-stage LLM evaluation modules (`benchmark_runner.py`, `latency_evaluator.py`, `conversation_evaluator.py`, `tool_evaluator.py`, `rag_evaluator.py`, `multilingual_evaluator.py`, `voice_evaluator.py`, `resource_monitor.py`, `scoring.py`, `report_generator.py`) with frozen BGE-small RAG evidence, deterministic datasets (`datasets/conversation_40.json`, `datasets/rag_25.json`, `datasets/hindi_hinglish_18.json`), and isolated Northstar mock execution.
- **Evaluated `qwen3:1.7b` Baseline (`Apache-2.0`, `Q4_K_M`, `think=false`, `ctx=2048`):**
  - Raw LLM (100 runs): `0.0623s` median TTFT, `0.3378s` median total, `97.06 tok/s` median, `100%` GPU offload (`1717 MiB` peak VRAM @ `ctx=4096`).
  - Intelligence & Tools: `92.5%` conversational (`37/40`, `0` hallucination-guard failures), `94.0%` Dev / `90.0%` Held-out tool completion (`96.0%` / `95.0%` tool selection, `0` unconfirmed side effects), `84.0%` RAG answer pass (`21/25`), `88.89%` Hindi/Hinglish text pass (`16/18`).
  - Reports & Artifacts: [`docs/phase510/`](docs/phase510/), [`experiments/phase510/results/summary.json`](experiments/phase510/results/summary.json), [`experiments/phase510/results/model_comparison.csv`](experiments/phase510/results/model_comparison.csv) (`qwen2.5:3b` and `qwen3:4b` remain `UNVERIFIED` pending explicit user approval to pull weights).

  ```powershell
  .\.venv\Scripts\python.exe experiments\phase510\benchmark_runner.py --models qwen3:1.7b qwen2.5:3b qwen3:4b --raw-runs 10 --voice-turns 5 --resume
  ```
