# OmniPlay — Technical Debt, Bugs & Risk Inventory

Verified directly against repository source code, test outputs, benchmark logs, and configuration files as of commit `367dce3`.

---

## 1. Historical Failing Scenario Audit (`step8_10_scenarios.json` Verification)

Four scenarios previously flagged in Phase 5.8 (`step8_10_scenarios.json`) were re-tested against current source code in Phase 5.9 (`docs/phase59/results/final/scenarios_10_p59.json`) and Phase 5.10 (`experiments/phase510/results/qwen3_1_7b/tool_calling.json`):

| Scenario ID | Phase 5.8 Status | Current Verified Status (Phase 5.9 & 5.10) | Verified Root Cause & Code Location |
| :--- | :---: | :---: | :--- |
| **`s4_builtin`** (`convert_units`: 10 miles -> km) | Failed | **FIXED & PASSING** (`2/2` P5.9 runs + P5.10) | Earlier failures came from harness calling `/reset` (404) instead of `/records/reset` plus missing schema parameter guidance; fixed by clarifying separate schema keys and unit descriptions in `agent_orchestrator.py` and `tool_registry.py`. |
| **`s6_confirm_flow`** (`create_appointment` -> awaiting confirm -> 1 record after confirm) | Failed | **FIXED & PASSING** (`2/2` P5.9 runs + P5.10) | Fixed by cleaning stale bookings via `/records/reset`, enforcing dynamic `today_utc` + booking-vs-availability rule (`agent_orchestrator.py#L64-L76`), and blocking fabricated dates (`_detect_ungrounded_placeholder_error()`). |
| **`s7_rag_plus_tool`** (Northstar refund window + `get_order_status("NR-1001")` inside multi-turn RAG session) | Failed | **STILL FAILING on `qwen3:1.7b`** (`False` in both P5.9 & P5.10; also echoed in `d45_rag_plus_order`, `h18_comb_rag_ord`) | **Model capacity limitation + RAG anchoring:** When retrieved `[UNTRUSTED_KNOWLEDGE_EVIDENCE]` already answers part of the prompt, `qwen3:1.7b` (`think=false`) stops after generating policy text and skips invoking secondary `get_order_status`. *Standalone non-RAG voice/chat order lookups pass `96%+`.* |
| **`s9_unk_ord_safe`** (`NR-9999` inside long noisy multi-turn RAG+tool session) | Failed | **STILL FAILING in noisy session (`False`), PASSING standalone** (`d25_ord_unk`, `h12_ord_unk`, `scenario_H` pass) | **Accumulated context confusion on `1.7B`:** After 3+ prior RAG/tool turns in session `s4`, `qwen3:1.7b` occasionally answers `"couldn't find"` or fabricates status from history instead of issuing `get_order_status("NR-9999")`. |

---

## 2. Prioritized Technical Debt Register

### A. Critical / Legal & Functional Gaps

| ID | Category | Issue & Evidence | Impact & Root Cause | Severity |
| :--- | :--- | :--- | :--- | :---: |
| **TD-01** | Legal / Open-Source | **Missing root `LICENSE` file + `GPL-3.0` transitive runtime dependency (`phonemizer`/`espeak-ng`)** ([THIRD_PARTY_LICENSE_INVENTORY.md](file:///c:/Users/hp/voice-ai-platform/docs/licensing/THIRD_PARTY_LICENSE_INVENTORY.md)) | `kokoro` / `kokoro-onnx` invoke `phonemizer` -> `espeakng-loader` (`GPL-3.0-or-later`). Without a root license and copyleft boundary decision, public/commercial distribution has legal ambiguity. | **Critical** |
| **TD-02** | AI Accuracy | **`qwen3:1.7b` secondary tool-skipping & bare word-math misses** (`tool_calling.json`, `multilingual.json`, `optimization.json`) | Skips tools on multi-intent RAG+tool queries (`s7_rag_plus_tool`, `d45`, `h18`) and Hinglish/Hindi math (`m05`, `m14`), plus fails rate arithmetic (`opt_reasoning`) with `think=false`. Needs larger `Apache-2.0` candidate evaluation (`qwen3:4b`) once approved. | **High** |
| **TD-03** | Architecture | **Single-worker process lock (`--workers 1`)** ([rate_limiter.py](file:///c:/Users/hp/voice-ai-platform/backend/core/rate_limiter.py), `voice_ticket_service.py`, `session_service.py`, `ingestion_manager.py`, `knowledge_cache.py`) | Rate limits, single-use WS tickets, per-session locks, ingestion queue, and embedding vector caches live in Python heap memory (`app.state`). Scaling past 1 worker breaks auth tickets and locks. | **High** (before prod scale) |

### B. Performance & Hardware Contention Bottlenecks

| ID | Category | Issue & Evidence | Observed Measurement / Mechanism | Severity |
| :--- | :--- | :--- | :--- | :---: |
| **TD-04** | Performance | **CPU Kokoro ONNX throttles severely on battery / RAM pressure** ([voice.json](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/qwen3_1_7b/voice.json)) | Kokoro ONNX 1st chunk jumped from `0.5801s` (AC power, P5.9) to `8.2729s–14.8366s` (battery `52–62%`, `0.60 GB` free RAM in P5.10). CUDA ONNXRuntime for Kokoro is untested vs PyTorch VRAM budget (`4 GB` total). | **High** |
| **TD-05** | Performance | **Cold-load disk paging risk under `16 GB` RAM** (observed during Phase 5.10 initial `task-3232` timeout) | Combined Whisper + BGE + Kokoro + Ollama + IDE processes pushed free host RAM down to `0.60–0.82 GB`, triggering slow memory-mapped reloads when unloading/loading models (`Keep-Alive`). | **Medium** |
| **TD-06** | Voice STT | **Hyphenated ID misrecognition in `base.en`** ([voice.json](file:///c:/Users/hp/voice-ai-platform/experiments/phase510/results/qwen3_1_7b/voice.json)) | Kokoro-spoken `"NR-1001"` transcribed as `"NR-101"` by Whisper `base.en`, causing `404` on real HTTP tools. Domain `vocabulary_hints` are supported in `Agent` but default to `None`; noisy speech needs `small.en` or slot confirmation fallback. | **Medium** |

### C. Security & Operational Observations

*(No active critical exploit found; verified hardening guards are strong, with localized hardening debts below.)*

| ID | Category | Observation & Exact File Location | Risk Assessment | Severity |
| :--- | :--- | :--- | :--- | :---: |
| **TD-07** | Security | **Same-origin playground CSRF relied on `Origin` check + cookie `SameSite=lax`** ([auth.py#L64-L70](file:///c:/Users/hp/voice-ai-platform/backend/routes/auth.py#L64-L70)) | Refresh cookie uses `/api/v1/auth` path, `HttpOnly`, `SameSite=lax`, plus explicit `Origin in CORS_ALLOWED_ORIGINS` check. However, requests *without* an `Origin` header bypass `_enforce_cookie_origin_csrf` unless CSRF token double-submit is added for cookie clients. (Note: `COOKIE_SECURE=true` default protects HTTPS production.) | **Low–Medium** |
| **TD-08** | Security | **SSRF IPv6 / multi-record DNS TOCTOU edge note** ([http_tool_service.py#L140-L185](file:///c:/Users/hp/voice-ai-platform/backend/services/http_tool_service.py#L140-L185)) | `_PinnedIPNetworkBackend` pins `resolved_ips[0]` and blocks redirects + metadata IPs (`169.254.169.254`, `fd00:ec2::254`) + private/loopback ranges (`unless dev_allow`). Keep `HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS=[]` in `.env` for production so localhost cannot be queried. | **Low** (Hardening invariant) |
| **TD-09** | Security | **Model outputs echoing untrusted tool/RAG text verbally** | Prompt fences `[UNTRUSTED_KNOWLEDGE_EVIDENCE]` and `[UNTRUSTED_TOOL_OUTPUT]` prevent unauthorized tool calls, though `1.7B` weights can still repeat misleading prose from an adversarial doc unless output filters/larger LLMs are used. | **Low–Medium** |
| **TD-10** | Database | **SQLite concurrency & nullable legacy `agents.owner_id`** ([agent.py](file:///c:/Users/hp/voice-ai-platform/backend/models/agent.py), `database.py`) | SQLite writer locks serialize concurrent ingestion + session persistence (mitigated partly by single `IngestionManager` yielding to voice). `agents.owner_id` remains `nullable=True` for Phase 4.1 backwards compatibility (hidden cleanly unless claimed via `backend.cli assign-legacy-agents`). | **Medium** |
| **TD-11** | Database | **Legacy schema constraint cleanup** (`sessions` vs `tool_executions` retention) | `TOOLS_EXECUTION_RETENTION_DAYS=30` exists in `Settings` ([config.py#L181](file:///c:/Users/hp/voice-ai-platform/backend/core/config.py#L181)), **NOT yet wired to any background purge job** (`tool_executions` grows unboundedly). Verified by inspecting `tool_executor.py` and `main.py`. | **Medium** |

### D. Feature, Frontend, Testing & Deployment Debt

| ID | Category | Finding & Evidence | Severity |
| :--- | :--- | :--- | :---: |
| **TD-12** | Voice UX | **Half-duplex only (no barge-in or AEC)** — server sets `accepting_audio = False` during TTS streaming until `playback_done` (`WS_PLAYBACK_ACK_TIMEOUT_SECONDS=60s`). | **High (Product Gap)** |
| **TD-13** | Ingestion | **Scanned PDFs fail with `ScannedPDFError`** — `text_extractor.py` intentionally rejects image-only PDFs (no OCR). | **Medium** |
| **TD-14** | Multilingual | **Hindi STT/TTS incomplete** — `base.en` is English-only; `high_accuracy` (`small`) enables Hindi **STT only**, because `kokoro-onnx` / Kokoro-82M lacks complete Hindi voice synthesis (`tts_hindi_supported=False`). `BAAI/bge-small-en-v1.5` is also English-only (`multilingual=False`). | **Medium** |
| **TD-15** | Frontend | **Playground (`frontend/playground/`) is a single developer page only** — cannot register/manage KBs, documents, tools, credentials, or API keys in UI; relies on Swagger `/docs` or curl. | **High (Phase 6)** |
| **TD-16** | Testing Gap | **Zero Playwright / automated live-DOM Chrome tests** (`test_browser_playground_and_static_assets_served` only checks HTML/JS HTTP 200), and **remote GitHub Actions CI (`ci.yml`) has not been verified** on `ubuntu-latest`. | **Medium** |
| **TD-17** | Deployment | **No `Dockerfile`, `docker-compose.yml`, `.dockerignore`, or production entrypoint** — deployment relies on manual `.venv`, external `ollama serve`, and manual asset downloads into `models/kokoro-onnx/`. | **High (Phase 6)** |
| **TD-18** | Context / Tokenizers | **`ContextManager` (`chars / 3.5`) & `rag_context_builder` (`chars / 3.2`) estimate tokens** rather than calling true Qwen3 BPE tokenization. | **Low** |
| **TD-19** | Auth / Tokenization | **No JWT access-token revocation / blocklist** — short `15m` TTL + refresh token family revocation handles logout cleanly, except compromised access tokens stay valid up to 15 min. | **Low** |
| **TD-20** | Unfinished Eval | **`qwen2.5:3b` and `qwen3:4b` remain unverified** until owner approves `~4.4 GB` download (`PHASE_5_10_MODEL_SELECTION.md`). Also note `experiments/phase510/results/` holds `.txt`/`.json` outputs directly in git. | **Medium** |
