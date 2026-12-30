# OmniPlay — Detailed System & Voice Pipeline Architecture

Every component, module boundary, thread model, queue, and protocol flow described below is verified directly against source files in [`backend/`](file:///c:/Users/hp/voice-ai-platform/backend/), [`engine/`](file:///c:/Users/hp/voice-ai-platform/engine/), [`frontend/playground/`](file:///c:/Users/hp/voice-ai-platform/frontend/playground/), and [`alembic/`](file:///c:/Users/hp/voice-ai-platform/alembic/).

---

## 1. High-Level System Architecture

OmniPlay is a **two-layer modular monolith** paired with an external local **Ollama** daemon:

```mermaid
flowchart TB
    Browser["Browser Playground / API Client\n(frontend/playground/app.js + AudioWorklet)"]
    API["FastAPI Control & Data Plane\n(backend/main.py — Uvicorn workers=1)"]
    Auth["Security & Rate Limits\n(JWT + Argon2id + API Keys + WS Tickets + Sliding Window)"]
    MM["ModelManager\n(backend/services/model_manager.py\nBoundedSemaphore + ThreadPoolExecutor + Locks)"]
    Engine["Local AI Engine (engine/)\nSilero VAD | Faster Whisper STT | Kokoro ONNX/PyTorch TTS | BGE Embeddings | Tool Calling | SentenceBuffer | VoiceNormalizer"]
    Data["Local Persistence Layer\nSQLite (voiceai.db, 15 tables, Float32 vector BLOBs)\n+ Private Files (data/knowledge_bases/)\n+ KnowledgeCache (LRU 32 MB)"]
    Ollama["Local Ollama Server\n(http://127.0.0.1:11434 — qwen3:1.7b)"]
    ExtHTTP["External HTTP / Webhook APIs\n(DNS-Pinned IP + Non-Redirect + Fernet Secrets + Human Confirmation)"]

    Browser <-->|"REST + SSE + Binary/JSON WS"| API
    API --> Auth
    API --> MM
    API <--> Data
    MM --> Engine
    Engine <-->|"Persistent httpx pool (/api/chat, think=false)"| Ollama
    API -->|"SSRF-hardened httpcore transport"| ExtHTTP
```

---

## 2. Backend & Middleware Request Lifecycle (`backend/main.py`)

1. **Process Thread Tuning (`backend/main.py#L6-L15`):** Before importing services, sets `OMP_WAIT_POLICY=PASSIVE`, `KMP_BLOCKTIME=0`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, and `torch.set_num_interop_threads(1)` to prevent PyTorch/Kokoro vs CTranslate2/Whisper OpenMP spin-wait thrashing.
2. **Application Lifespan (`lifespan`):**
   - Calls `validate_auth_settings(settings)` (fails fast if `JWT_SECRET_KEY` is weak or `<32` chars).
   - Instantiates `ModelManager`, starts `IngestionManager` background worker (recovering stale `queued`/`processing`/`embedding` docs as `failed`), initializes `KnowledgeCache`, `SessionLockManager`, `WebSocketManager`, `VoiceTicketManager`, `InMemoryRateLimiter`, and `MetricsCollector`.
3. **HTTP Middleware (`observability_and_rate_limit_middleware`):**
   - Resolves or generates `X-Request-ID`, classifies route into `auth_login` (`10/m`), `auth_register` (`5/m`), `inference` (`30/m`), or `rest` (`120/m`), enforces sliding-window IP quota (ignoring `X-Forwarded-For` unless `TRUST_PROXY_HEADERS=true`), records Prometheus-style latency metrics, and injects `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.

---

## 3. Authentication & WebSocket Handshake Architecture

```mermaid
sequenceDiagram
    participant C as Client / Playground JS
    participant Auth as /api/v1/auth/* & /sessions/{id}/token
    participant DB as SQLite (users, api_keys, refresh_tokens)
    participant WS as WS /ws/voice/{session_id}

    C->>Auth: POST /api/v1/auth/login (email, password)
    Auth->>DB: Verify Argon2id hash -> Store SHA256(refresh_token) + family_id
    Auth-->>C: JWT access_token (memory-only, 15m) + HttpOnly refresh cookie (7d)
    C->>Auth: POST /api/v1/sessions/{id}/token (Bearer JWT or ApiKey)
    Auth-->>C: Single-use ws_ticket (in-memory VoiceTicketManager, 60s TTL)
    C->>WS: Connect WS /ws/voice/{id} (Origin checked + rate limited)
    C->>WS: Frame 1 (5s timeout): {"type":"auth","ticket":"..."}
    WS->>WS: consume_ticket() (atomic single-use) + _validate_handshake_session()
    WS-->>C: {"type":"ready"} -> {"type":"listening"}
```

- **Swagger UI Integration (`backend/core/dependencies.py`):** Defines both `HTTPBearer(scheme_name="BearerAuth")` and `APIKeyHeader(name="X-API-Key", scheme_name="DeveloperAPIKey")` exposed via `document_authentication()`, supporting `Authorization: Bearer`, `Authorization: ApiKey`, and `X-API-Key` (`Authorization` takes precedence; admin/credential/API-key endpoints strictly enforce `require_jwt_user`).

---

## 4. Real-Time Voice Pipeline Architecture (Exact Verified Trace)

Trace verified across [`frontend/playground/audio-worklet.js`](file:///c:/Users/hp/voice-ai-platform/frontend/playground/audio-worklet.js), [`backend/routes/websocket.py`](file:///c:/Users/hp/voice-ai-platform/backend/routes/websocket.py), and [`backend/services/realtime_voice_service.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/realtime_voice_service.py):

```mermaid
flowchart LR
    Mic["Browser Mic (48 kHz)"] --> Worklet["AudioWorklet anti-aliased downsample\n-> 16 kHz PCM16 LE (1024 samples)"]
    Worklet -->|"Binary WS frames (80 fps cap)"| Buf["StreamingAudioBuffer\n(pre-buffer=10 frames, aligned 512 samples)"]
    Buf --> VAD["Per-WS Silero VADSession\n(thresh=0.5, silence=500ms, min_speech=128ms)"]
    VAD -->|"speech_ended (accepting_audio=False)"| STT["Faster Whisper (stt_infer_lock)\nbase.en / small + vocabulary_hints\n+ is_hallucinated_transcript()"]
    STT -->|"transcript JSON"| Orch["Unified Turn Preparation\n(ContextManager / RAG / AgentOrchestrator)"]
    Orch -->|"Streaming tokens / fallback reply"| SB["SentenceBuffer\n(min=6, max=110, first_clause=12, first_max=60)"]
    SB -->|"Plain-text spoken segment"| Norm["normalize_text_for_speech()\n(LaTeX vs currency, no MD/URLs)"]
    Norm -->|"Bounded text_queue (maxsize=8)"| TTS["Kokoro ONNX / PyTorch Worker Thread\n(tts_infer_lock, stream_pcm 24 kHz)"]
    TTS -->|"pcm16_bytes -> backpressured out_queue (32)"| Play["Web Audio API AudioBufferSourceNode\nSequential nextPlayTime scheduling -> playback_done"]
```

### Detailed Step-by-Step Mechanics & Deviations
1. **Browser Audio Capture (`audio-worklet.js`):** Captures hardware sample rate (typically `48 kHz`), performs streaming box-filtered anti-aliased decimation with continuity (`prevSample`, `phase`) to **`16,000 Hz` mono PCM16 LE** (`1024`-sample chunks = `2048` bytes), computing frame RMS even when muted. Mutes immediately when `set_muted` is toggled during assistant playback (**half-duplex**).
2. **Server Buffering & Silero VAD (`websocket.py#L530-L620`):**
   - `StreamingAudioBuffer.push_pcm16()` validates alignment/size (`<=65536` bytes) and slices `512`-sample (`32 ms`) float32 frames.
   - `VADSession.process_frame()` invokes Silero VAD state tensors cleanly per WebSocket without hardware audio I/O. On threshold crossing (`>=0.5`), prepends `10` rolling pre-buffer frames (`320 ms`) to preserve initial phonemes and emits `speech_started`.
   - If speech fails active-frame checks (`min_speech_ms=128`), emits `cancel` -> resets buffer -> emits `listening` (zero STT/LLM wasted compute). On `500 ms` trailing silence (`silence_ms`) or `30s` max capture, pops utterance, sets **`accepting_audio = False`**, emits `speech_ended`, and spawns `execute_realtime_voice_turn()`.
3. **Concurrency & Turn Isolation:** Acquires non-blocking per-session lock (`SessionLockManager`) + global inference semaphore (`ModelManager.try_acquire_inference_slot()`, `MAX_CONCURRENT_INFERENCE=1`).
4. **STT Stage (`engine/stt.py`, `backend/services/stt_service.py`):**
   - Separates cold `model_manager.get_stt()`, `_prepare_waveform()` (DC removal + quiet-gain normalization + resample check), and Whisper `transcribe()` execution (`beam_size`, `hotwords`/`initial_prompt` from `vocabulary_hints`, `no_speech_threshold=0.6`, `vad_filter=False` because Silero already segmented the utterance).
   - Rejects empty text, high `no_speech_prob` (`>=0.85`), or `is_hallucinated_transcript()` regex loops cleanly via recoverable `EmptyTranscriptionError`.
5. **Dual Execution Path After STT (`realtime_voice_service.py#L448-L545`):**
   - **Tools Disabled (`snapshot.tools_enabled=False`):** Calls `prepare_rag_turn_sync()` (optional retrieval) then streams Ollama tokens directly via `llm.stream_stateless()` into `SentenceBuffer`, yielding **true token-by-token overlap** between LLM generation and Kokoro TTS synthesis.
   - **Tools Enabled (`snapshot.tools_enabled=True`):** Delegates to `orchestrate_agent_turn_sync()`, which performs retrieval -> non-streaming `generate_with_tools()` rounds (`max=2`, `temp=0.0`? note config default vs snapshot temp) -> executes authorized tools -> **streams final answer token-by-token via `on_text_token` callback directly into `SentenceBuffer`!** *(Note: when a side-effect tool hits `awaiting_confirmation`, orchestration halts before tool execution and emits `tool_confirmation_required` + spoken confirmation prompt.)*
6. **Spoken Normalization & Streaming TTS:** Every `SentenceBuffer` clause passes through `normalize_text_for_speech()` (strips Markdown/URLs/tool tags, expands `$90`/`₹749` currency & `%`, unwraps `$...$` LaTeX safely) **strictly inside `_push_tts_segment()`** so saved `messages.content` and `assistant_text_delta` preserve full formatting! `_tts_worker` pops from `text_queue`, calls `ONNXTTSProvider.stream_pcm()` under `tts_infer_lock`, converts to `24 kHz` PCM16 LE, emits `audio_start`, `audio_first_sent` (when first binary frame flushes on socket), binary frames, and `audio_end`.
7. **Atomic Persistence & Playback Sync:** `_persist_turn_atomic()` saves BOTH `user` and `assistant` `Message` rows (with `sources_json`) inside one transaction only after uncancelled completion. Client drains `AudioBufferSourceNode` queue and sends `playback_done` (or server times out safely after `WS_PLAYBACK_ACK_TIMEOUT_SECONDS=60s`) before setting `accepting_audio = True` and sending `listening`.

---

## 5. RAG Pipeline Architecture

```mermaid
flowchart TB
    Upload["POST /knowledge-bases/{id}/documents\n(PDF / TXT / MD, max 10 MB, SHA-256 dedup)"]
    Storage["storage_service.py\nPrivate sandboxed root data/knowledge_bases/{owner}/{kb}/{key}"]
    Queue["IngestionManager (daemon thread, max_queue=32)\nYields to voice turns via pause checkpoint"]
    Pipe["document_processor.py\npypdf/UTF-8 extract -> TextChunker (BGE WordPiece 256 tok / 32 overlap)\n-> EmbeddingProvider (BAAI/bge-small-en-v1.5, 384-d CPU) -> Float32 BLOB"]
    Search["vector_search_service.py + retrieval_service.py\nKnowledgeCache (32 MB LRU) + NumPy Cosine Dot Product + Lexical Term Boost\n(threshold=0.45, top_k=3, exact scan cap=25k chunks)"]
    Prompt["rag_context_builder.py\n[UNTRUSTED_KNOWLEDGE_EVIDENCE] (700 Qwen tok budget) + policy grounding"]

    Upload --> Storage --> Queue --> Pipe --> Search --> Prompt
```

- **Smart Turn Gating (`retrieval_policy.py`):** Skips wasteful RAG queries on short greetings/acknowledgements; expands short follow-up questions with recent user history.
- **Compatibility Enforcement (`embedding_service.py`):** Rejects vector comparison across mismatched embedding model IDs, dimensions (`!=384`), or revisions until documents are reprocessed.

---

## 6. Agent Orchestration & Human Confirmation Architecture

```mermaid
flowchart TD
    UserQ["User Input (+ Optional RAG Evidence)"] --> Guard1["Filter active AgentTools\n(read_only_only policy drops side_effect tools before LLM!)"]
    Guard1 --> Loop["Bounded Loop (TOOLS_MAX_ROUNDS=2, max_tool_calls_per_turn)"]
    Loop --> LLMTool["Ollama /api/chat (tools JSON schemas, think=false)"]
    LLMTool -->|"No tool calls"| Stream["Final Text Response"]
    LLMTool -->|"Tool calls requested"| Validate["tool_calling.py + _detect_ungrounded_placeholder_error()\nSchema Draft2020-12 + depth/size + grounded entity check"]
    Validate -->|"Invalid / Ungrounded"| ErrFeed["Feed error JSON in tool role back to LLM"] --> Loop
    Validate -->|"Valid Read-Only (no confirm)"| ExecRO["Execute Builtin (AST) or Pinned HTTP GET -> Sanitize (<=4000 chars)"] --> Loop
    Validate -->|"Side-Effect / confirm_all"| Hold["Create ToolExecution (status=awaiting_confirmation, args SHA-256, 300s TTL)"]
    Hold --> Emit["Emit tool_confirmation_required -> Halt execution loop cleanly"]
    Emit --> Confirm["POST /api/v1/tool-executions/{id}/confirm\nAtomic SQL UPDATE claim + owner & permission re-check + execute ONCE"]
```

- **SSRF Hardening (`http_tool_service.py`):** Enforces explicit allowlists (`HTTP_TOOLS_ALLOW_HOSTS` / empty prod `HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS`), HTTPS requirement, allowed ports `[443]`, zero userinfo/redirects, DNS resolution check rejecting private/loopback/link-local/metadata IPs (`169.254.169.254`, `fd00:ec2::254`), and `_PinnedIPNetworkBackend` TCP socket pinning to defeat DNS rebinding. Side-effect timeouts enter `unknown_outcome` without unsafe automatic retries.

---

## 7. Database Entity-Relationship Diagram (`15` Tables)

```mermaid
erDiagram
    users ||--o{ api_keys : owns
    users ||--o{ refresh_tokens : holds
    users ||--o{ agents : owns
    users ||--o{ knowledge_bases : owns
    users ||--o{ tools : owns
    users ||--o{ tool_credentials : owns
    users ||--o{ tool_executions : owns
    agents ||--o{ sessions : runs
    sessions ||--o{ messages : contains
    agents ||--o{ agent_knowledge_bases : links
    knowledge_bases ||--o{ agent_knowledge_bases : linked_to
    knowledge_bases ||--o{ documents : stores
    documents ||--o{ document_chunks : splits_into
    document_chunks ||--|| document_embeddings : embeds_to
    agents ||--o{ agent_tools : attaches
    tools ||--o{ agent_tools : attached_to
    tool_credentials ||--o{ tools : authenticates
    tools ||--o{ tool_executions : logs
    sessions ||--o{ tool_executions : records
```
