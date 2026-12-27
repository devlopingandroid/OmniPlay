# OmniPlay Phase 5.9 — ChatGPT Technical Handover

**Project:** OmniPlay – Open Voice AI Platform (`C:\Users\hp\voice-ai-platform`)  
**Previous Audited Commit:** `52c10e5` (`main`) + uncommitted **Phase 5.9 Stabilization Changes**  
**Alembic Head:** `834461ffc6ef` | **Test Suite:** **`139 passed in 58.32s`** (`0` failed, `0` skipped)

---

## 1. What Was Implemented & Fixed in Phase 5.9

1. **GitHub Actions CI & Dependency Hygiene (`.github/workflows/ci.yml`, `requirements.txt`):**
   - Pinned `; sys_platform == "win32"` markers onto `pywin32==312` and `win32_setctime==1.2.1` inside `requirements.txt` so Linux Ubuntu CI can install cleanly from `requirements.txt` with CPU PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`) and zero duplicate package lists.
   - Added `libsndfile1` + `espeak-ng`, `actions/setup-python@v5` pip cache, `permissions: contents: read`, full Ruff scope (`backend engine alembic tests load_tests experiments`), and offline HuggingFace env guards (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `EMBEDDING_LOCAL_FILES_ONLY=true`).
   - *Verification note:* Validated locally via `yaml.safe_load`, `pip check`, Ruff, and `pytest_phase59_config_consistency.py`; actual remote GitHub Actions execution remains **UNVERIFIED** until pushed later.
2. **100% Configuration Consistency (`.env.example`, `backend/core/config.py`, `README.md`):**
   - Synced all `135/135` `Settings` fields into `.env.example` (adding `REFRESH_COOKIE_NAME`, `TRUST_PROXY_HEADERS`, `RATE_LIMIT_MAX_BUCKETS`, `VAD_MIN_SPEECH_MS`, `KNOWLEDGE_MIN_MEANINGFUL_CHARS`, `EMBEDDING_MODEL_REVISION`, `EMBEDDING_QUERY_INSTRUCTION`) and updated stale values (`STT_DEVICE=auto`, `TTS_ONNX_INTRA_OP_THREADS=4`, `RETRIEVAL_SIMILARITY_THRESHOLD=0.45`). Preserved secure placeholders.
3. **Third-Party Licensing Audit (`docs/licensing/THIRD_PARTY_LICENSE_INVENTORY.md`):**
   - Audited `.venv` package metadata and model weight licenses (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `MPL-2.0`), documenting that `phonemizer` / `eSpeak NG` carry **`GPL-3.0-or-later`** obligations while leaving OmniPlay's own root `LICENSE` choice explicitly open for owner approval.
4. **Orchestration, Grounding & Identity Hardening (`agent_orchestrator.py`, `context_manager.py`, `tool_registry.py`):**
   - Injected `Current UTC date` cleanly for relative `today`/`tomorrow` lookups.
   - Added model-agnostic ungrounded placeholder blocking (`_detect_ungrounded_placeholder_error`) inside `agent_orchestrator.py` preventing fabricated pre-2025 dates (`2023-10-15`), unmentioned dates/order IDs, and `'User'`/`'Customer'`/`'Unknown'` strings from triggering external calls or bogus pending confirmations.
   - Sharpened user-supplied ID rules (removing literal example IDs that poisoned Qwen attention), added degree aliases (`degrees celsius/fahrenheit/kelvin`) and schema property descriptions in `tool_registry.py`, and clarified assistant self-identification in `_IDENTITY_RULE_SUFFIX`.
5. **Voice-Friendly TTS Normalization (`engine/voice_normalization.py`, `engine/text_buffer.py`, voice services):**
   - Implemented `normalize_text_for_speech()` applied strictly before TTS synthesis (`realtime_voice_service.py`, `voice_service.py`, `conversation_service.py`) so stored DB/JSON text remains untouched while Kokoro receives spoken forms: unwraps LaTeX `$90$` / `$ 347 \times 829 $` cleanly (`90`, `347 times 829`), speaks currency `$90` / `₹749/month`, converts `%`, strips Markdown headings/bullets/bold/code blocks/URLs/raw tool syntax, and keeps negatives (`-5.5`), decimals (`3.14`), times (`14:00`), and order IDs (`NR-1001`) intact. `SentenceBuffer` avoids splitting mid-`$...$`.

---

## 2. Latest Verified Test & Benchmark Results

- **Checks:** `pip check` clean | `alembic current` -> `834461ffc6ef (head)` | `ruff check backend engine alembic tests load_tests experiments` clean | `pytest tests -v` -> **`139 passed in 58.32s`** (`129` existing + `10` Phase 5.9 regression tests).
- **70-Case Real `qwen3:1.7b` Evaluation (`docs/phase59/results/final/orch_eval_p59.json`):**
  - Dev (`50`): `86.0% -> 96.0%` pass (`88.0% -> 96.0%` tool selection), median latency `0.6105s`, `0` unconfirmed side effects.
  - Held-out (`20`): `80.0% -> 90.0%` pass (peaked at `95.0%`), `85.0% -> 95.0%` tool selection, median latency `0.5570s`, `0` unconfirmed side effects.
- **Repeated 10-Scenario Integration (`scenarios_10_p59.json`):** `9/11` boolean checks + `[200, 429]` concurrent lock passed identically across 2/2 runs.
- **RAG (`rag_p59.json`, 20 runs):** `Recall@1 = 1.0`, `Recall@3 = 1.0`, `MRR = 1.0`, `unknown_rejection_rate = 1.0`, uncached retrieval `14.1 ms`.
- **E2E Real WS Voice (`ws_e2e_p59.json`, 5 warm turns, Fast Profile, AC power, CUDA `base.en` + `qwen3:1.7b` + `kokoro-onnx`):** Median speech-end to 1st audio sent **`0.9870s`** (`P95: 1.0049s`), STT `0.2785s`, LLM TTFT `0.0679s`, SentenceBuffer `0.0102s`, TTS 1st chunk `0.5801s`, `0` negative metrics. VRAM `2256 MiB / 4096 MiB`.

---

## 3. What Still Fails / Known Limitations & Next Recommended Phase

1. **Remaining `qwen3:1.7b` Compact-Model Limitations:**
   - Inside accumulated multi-turn RAG histories (`s7_rag_plus_tool`, `s9_unk_ord_safe`), `qwen3:1.7b` still occasionally skips `get_order_status` or mimics prior patterns instead of issuing a tool call.
   - Multi-turn mental arithmetic (`d41_mt_calc_after_kb`) and sequential same-session booking right after a rejected booking (`Scenario E` same-session) remain intermittent.
   - When combined CUDA Whisper + Ollama + BGE run concurrently, process RSS reaches `~2.26 GB` alongside `~2.26 GB` VRAM (`RTX 3050 4 GB`).
2. **Unverified Items:** Remote GitHub Actions CI run (`ci.yml`), live interactive browser mic/Confirm-UI clicks in Chrome, and `qwen3:4b`/`qwen2.5:3b` model comparisons (kept unpulled in Phase 5.9).
3. **Recommended Next Steps:**
   - Review `docs/licensing/THIRD_PARTY_LICENSE_INVENTORY.md`, choose & add root `LICENSE`, and commit/push Phase 5.9 cleanly to verify GitHub Actions CI remotely.
   - Run quick live Chrome manual check of `/playground`, then begin **Phase 6** (Containerization `Dockerfile`/`docker-compose`, PostgreSQL + Redis distributed state to remove `--workers 1` lock, and React/Next.js dashboard consuming `/api/v1/*`).

### Exact Reproduction Commands
```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\alembic.exe current
.\.venv\Scripts\python.exe -m ruff check backend engine alembic tests load_tests experiments
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe experiments\phase59_benchmark.py --stage all --repeats 2
```
