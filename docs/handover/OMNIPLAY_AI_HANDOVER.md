# OmniPlay — AI Assistant Technical Handover Guide

This document is self-contained for any incoming AI engineering assistant continuing OmniPlay development from commit `367dce3` on `main`. Read this alongside [`OMNIPLAY_CURRENT_STATUS.md`](file:///c:/Users/hp/voice-ai-platform/docs/handover/OMNIPLAY_CURRENT_STATUS.md), [`OMNIPLAY_ARCHITECTURE.md`](file:///c:/Users/hp/voice-ai-platform/docs/handover/OMNIPLAY_ARCHITECTURE.md), and [`OMNIPLAY_TECHNICAL_DEBT.md`](file:///c:/Users/hp/voice-ai-platform/docs/handover/OMNIPLAY_TECHNICAL_DEBT.md).

---

## 1. Ground Rules & Non-Negotiable Architecture Invariants

1. **Preserve Security Boundaries:**
   - Never bypass `get_current_principal`, `require_jwt_user`, `require_scopes`, or owner-scoped `owner_id` filtering.
   - Never relax SSRF protections in [`http_tool_service.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/http_tool_service.py) (`HTTP_TOOLS_REQUIRE_HTTPS=true`, `HTTP_TOOLS_ALLOW_REDIRECTS=false`, `HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS=[]` in production defaults).
   - Never auto-execute `side_effect` tools or replace single-use `arguments_hash`-bound human confirmations in [`tool_confirmation_service.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/tool_confirmation_service.py).
   - Never execute arbitrary LLM-generated code or shell commands (`eval`/`exec` prohibited).
2. **Preserve Session & Profile Contracts:**
   - Existing active sessions read frozen configuration from `sessions.snapshot_*` columns — never mutate running sessions when an `Agent` is edited.
   - `MODEL_PROFILES` (`fast`, `balanced`, `high_accuracy`) must remain backward-compatible; English-only Whisper models (`base.en`, `small.en`, etc.) must reject non-`en` agent languages cleanly.
3. **Preserve Database Migration Integrity & Local State:**
   - Schema changes require reversible `alembic` migrations anchored on `834461ffc6ef (head)`.
   - Never commit or leak `.env`, `voiceai.db`, `data/`, or `models/`. Tests must always use isolated temporary SQLite databases (`tmp_path`).
4. **Preserve Voice Pipeline Threading & Normalization Contracts:**
   - Keep `OMP_WAIT_POLICY=PASSIVE`, `KMP_BLOCKTIME=0`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4` at the top of `backend/main.py` before AI imports.
   - Keep `normalize_text_for_speech()` strictly at TTS input boundaries so stored `messages.content` and REST chat output retain original formatting.
   - Keep HuggingFace offline env vars (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `EMBEDDING_LOCAL_FILES_ONLY=true`) in automated test suites & CI so tests never reach HuggingFace over the network.

---

## 2. Current Hardware & Runtime Reality (Consumer Laptop Baseline)

- **Host Specs:** `12th Gen Intel Core i5-12500H`, `16 GB` RAM (`15.68 GB` usable), `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MiB` VRAM), Windows 11, Python `3.12.7` in `.venv`, Ollama `0.40.26`.
- **VRAM Budget Reality:** With `STT_DEVICE=auto` (Faster Whisper `base.en` CUDA `int8_float16`) + `qwen3:1.7b` (`100%` GPU offload @ `ctx=2048/4096`), peak observed VRAM is **`1707–2256 MiB / 4096 MiB`**. Larger 4B LLMs (`qwen3:4b`) have very tight VRAM headroom alongside CUDA Whisper (`MAX_CONCURRENT_INFERENCE=1` MUST stay `1` on this hardware).
- **AC Power vs Battery Warning:** On AC power, Fast Profile E2E achieves **`0.9870s` median speech-end-to-first-audio** (`0.5801s` Kokoro TTS 1st chunk). On battery, CPU throttling causes Kokoro ONNX 1st chunk latency to spike (`8.27s+`). Always ensure **AC power + >4 GB free RAM** when benchmarking latency.

---

## 3. Immediate Priorities for Next Session

1. **Pending User Approval (`Phase 5.10` Completion):** Only **`qwen3:1.7b`** (`72.78/100` under battery run; `94%` dev / `90%` held-out tools; `92.5%` conv; `84%` RAG; `0.0623s` TTFT) is evaluated. **`qwen2.5:3b`** (`~1.9 GB`, Non-Commercial Qwen Research License) and **`qwen3:4b`** (`~2.5 GB`, `Apache-2.0`) remain **`UNVERIFIED`**. Do NOT pull them without explicit permission (`~4.4 GB` total vs `~21.6 GB` free disk). Once approved, run on AC power:
   ```powershell
   .\.venv\Scripts\python.exe -u experiments\phase510\benchmark_runner.py --models qwen3:1.7b qwen2.5:3b qwen3:4b --raw-runs 10 --voice-turns 5 --resume
   ```
2. **Pre-Phase-6 Cleanup (`Track 0`):**
   - Ask owner to select root `LICENSE` (`Apache-2.0` vs `MIT`) and decide `phonemizer`/`eSpeak NG` (`GPL-3.0`) isolation or replacement.
   - Implement scheduled cleanup or CLI retention prune honoring `TOOLS_EXECUTION_RETENTION_DAYS=30`.
   - Verify `.github/workflows/ci.yml` live on GitHub Actions.
3. **Begin Phase 6 (in owner-prioritized order):** Containerization (`Dockerfile`/`docker-compose.yml`), PostgreSQL+Redis multi-worker state extraction, React admin console, and full-duplex barge-in.

---

## 4. Essential Operating & Verification Commands

```powershell
# Dependency, migration, and lint verification
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\alembic.exe current
.\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments
.\.venv\Scripts\python.exe -m pytest tests -v

# Start local API + browser playground (/playground) + Swagger (/docs)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1

# Local admin user bootstrap & legacy agent ownership claim
.\.venv\Scripts\python.exe -m backend.cli create-user --email admin@example.com --name "Admin" --admin
.\.venv\Scripts\python.exe -m backend.cli assign-legacy-agents --user-id <USER_UUID>
```

---

## 5. First-Read File Reading Order for Any Incoming AI Engineer

1. [`docs/handover/OMNIPLAY_MASTER_CONTEXT.md`](file:///c:/Users/hp/voice-ai-platform/docs/handover/OMNIPLAY_MASTER_CONTEXT.md) & [`OMNIPLAY_CURRENT_STATUS.md`](file:///c:/Users/hp/voice-ai-platform/docs/handover/OMNIPLAY_CURRENT_STATUS.md) — system scope, verified baseline, metrics.
2. [`backend/core/config.py`](file:///c:/Users/hp/voice-ai-platform/backend/core/config.py) & [`backend/core/profiles.py`](file:///c:/Users/hp/voice-ai-platform/backend/core/profiles.py) — all 135 runtime settings and model profile rules.
3. [`backend/main.py`](file:///c:/Users/hp/voice-ai-platform/backend/main.py) — middleware, rate limiting buckets, routers, thread tuning, lifespan managers.
4. [`backend/services/model_manager.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/model_manager.py) — lazy singleton loaders, locks, concurrency semaphore, warmup.
5. [`backend/routes/websocket.py`](file:///c:/Users/hp/voice-ai-platform/backend/routes/websocket.py) & [`backend/services/realtime_voice_service.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/realtime_voice_service.py) — real-time voice turn pipeline and WebSocket protocol.
6. [`backend/services/agent_orchestrator.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/agent_orchestrator.py), [`tool_executor.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/tool_executor.py), [`tool_confirmation_service.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/tool_confirmation_service.py), [`http_tool_service.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/http_tool_service.py) — unified RAG+Tool loop, confirmation state machine, and SSRF protection.
7. [`backend/services/rag_service.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/rag_service.py) & [`vector_search_service.py`](file:///c:/Users/hp/voice-ai-platform/backend/services/vector_search_service.py) — hybrid semantic search & prompt-injection fencing.
8. [`frontend/playground/app.js`](file:///c:/Users/hp/voice-ai-platform/frontend/playground/app.js) & [`audio-worklet.js`](file:///c:/Users/hp/voice-ai-platform/frontend/playground/audio-worklet.js) — client capture, playback scheduling, auth, and tool confirmations.
