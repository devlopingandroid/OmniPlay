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
│   │   ├── stt.py           # Speech-to-Text upload API (/api/v1/stt)
│   │   ├── tts.py           # Text-to-Speech WAV synthesis (/api/v1/tts)
│   │   └── voice.py         # End-to-end voice-to-voice API (/api/v1/voice)
│   ├── schemas/
│   │   ├── __init__.py      # Typed Pydantic response schemas
│   │   ├── agent.py         # AgentCreate, AgentUpdate, AgentResponse, AgentListResponse
│   │   ├── chat.py          # ChatRequest, ChatResponse, ChatMetrics
│   │   ├── message.py       # MessageCreate, MessageResponse
│   │   ├── session.py       # SessionCreate, SessionResponse
│   │   ├── stt.py           # STTResponse
│   │   ├── tts.py           # TTSRequest
│   │   └── voice.py         # VoiceResponseHeaders
│   ├── models/
│   │   ├── __init__.py      # Shared model exports registered on Base.metadata
│   │   ├── base.py          # DeclarativeBase + naming conventions + UTC helper
│   │   ├── agent.py         # Agent ORM model (agents)
│   │   ├── session.py       # ConversationSession ORM model (sessions)
│   │   └── message.py       # Message ORM model (messages)
│   └── services/
│       ├── __init__.py
│       ├── agent_service.py # Agent persistence & business logic
│       ├── llm_service.py   # Stateless & SSE Ollama inference using agent config
│       ├── model_manager.py # Thread-safe model lifecycle & bounded concurrency
│       ├── stt_service.py   # WAV upload validation & Faster Whisper orchestration
│       ├── tts_service.py   # Kokoro WAV synthesis orchestration
│       └── voice_service.py # Voice-to-voice STT -> LLM -> TTS pipeline
├── alembic/                 # Database migrations (env.py + versions/)
├── alembic.ini
├── tests/                   # Automated pytest suite (isolated temporary SQLite DB)
├── engine/                  # Existing Phase 2–3 local voice AI engine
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

## Current Limitations (Phase 4.4)

- **Stateless inference only:** Chat and voice endpoints do not persist conversation turns in `sessions` / `messages` yet.
- **No authentication or tenant ownership:** Keep the server bound to `127.0.0.1`; do not expose publicly.
- **Single-worker & conservative concurrency:** Default `MAX_CONCURRENT_INFERENCE=1` targets local 4 GB VRAM / 16 GB RAM hardware.
- **Native cancellation note:** Disconnecting or timing out an HTTP request closes SSE/upstream Ollama streams, while in-flight native C++/PyTorch STT/TTS calls run to completion before freeing capacity.
- **No WebSocket audio streaming, RAG, or agent tool calling yet.**

---

## Upcoming Development Phases

- **Phase 4.5:** Persistent conversation sessions & message history APIs.
- **Phase 4.6:** Real-time WebSocket bidirectional voice streaming.
