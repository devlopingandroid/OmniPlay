# OmniPlay — Phase 5.10 Final ChatGPT Technical Handover

**Prepared:** January 2, 2027  
**Repository:** `https://github.com/devlopingandroid/OmniPlay` (`C:\Users\hp\voice-ai-platform`)  
**Branch / Base Commit / Alembic Head:** `main` @ `eca32e8` (clean production tree; new benchmark harness under `experiments/phase510/ext/` and reports under `docs/phase510/`, **not committed**) | Alembic `834461ffc6ef (head)`  
**Regression Verification (Post-Evaluation):** `pip check` clean (`0` broken), `alembic current` at `834461ffc6ef (head)`, `ruff check` (`All checks passed!`), **`pytest tests -v`: `139 passed in 73.20s`**.

---

## 1. Completed Phase 5.10 Scope
Phase 5.10 + the Phase 5.10 Extension executed matched AC-powered local LLM, VRAM, STT, TTS, and 30-minute continuous stability evaluations across `qwen3:1.7b` (baseline) and `qwen3:4b` (explicitly pulled Q4_K_M candidate):
- Installed Ollama models preserved cleanly: `qwen3:1.7b` (`1.4 GB`, `Q4_K_M`) and `qwen3:4b` (`2.5 GB`, `Q4_K_M`, digest `359d7dd4...`). No unapproved models pulled (`qwen2.5:3b` NOT pulled). Production defaults in `backend/core/config.py` and `backend/core/profiles.py` preserved untouched.
- Implemented reproducible extension suite under [experiments/phase510/ext/](../../experiments/phase510/ext/ext_runner.py) (`vram_probe.py`, `voice_ext_evaluator.py`, `failure_investigator.py`, `whisper_order_id_eval.py`, `kokoro_tuning_eval.py`, `stability_runner.py`, `ext_runner.py`).

## 2. Authoritative AC-Powered Results Summary

| Category | `qwen3:1.7b` | `qwen3:4b` (`Thinking`) | Key Cause / Insight |
| :--- | :--- | :--- | :--- |
| **GPU Offload / Peak VRAM** | **`100.0%`** / `1845 MiB` | `72.2%` (`ctx=2048`) / `2619 MiB` | `4B` spills `27.8%` to system RAM; `1.7B` stays 100% resident with Whisper CUDA (`161 MiB`). |
| **Raw TTFT / TPS (AC)** | **`0.0585 s`** / **`121.91 tok/s`** | `0.0702 s` / `34.43 tok/s` | `-71.8%` decode throughput on `4B`. |
| **Conversation (`40`) / RAG (`25`) / Multi (`18`)** | **`95.0%`** / **`84.0%`** / **`88.89%`** | `67.5%` / `68.0%` / `55.56%` | `qwen3:4b` (`Thinking-2507`) ignores `think=False` in `message.content`, overflowing concise limits with CoT prose. |
| **Tools (`50` dev / `20` heldout / `10` integ)** | **`96%` / `90%` / `8/10`** (`workflow_correct=True`; `95.5%` blended, `67/70` = `95.71%` weighted) | `38%` / `45%` / `4/10` (`workflow_correct=False`; `41.5%` blended, `28/70` = `40.00%` weighted) | `4B` scored `0/8` builtin calls and burned `~6.96 s` narrating plans. Backend blocked all unconfirmed side effects (`0`). |
| **WebSocket Voice (`54` turns A–I)** | **`54/54` (`100%`)**, Cond A `4.7982 s`, Cond I `2.0441 s` | **`18/54` (`33.3%`; `36/54` failed)**, Cond A `0/10` | `4B` spoke up to `40.79 s` of CoT audio, exceeding `30 s` test WS inactivity timeout. |
| **30-Min Stability (`qwen3:4b`, `120 s` WS)** | *(Pre-validated stable)* | **`77/77` OK (`1819.03 s`), `74°C` peak** | Hardware/VRAM stable (`2525 -> 2543 MiB`), `0` leaks, but slow (`8.26–8.68 s` 1st audio). |
| **Final Verdict / Weighted Score** | **KEEP (`79.28`, Eligible)** | **REJECT (`42.39`, Disqualified)** | Keep `qwen3:1.7b` as default across `fast`, `balanced`, and `high_accuracy`. |

### Additional Subsystem Findings
- **Whisper `base.en`:** `cuda/int8_float16` takes only `161 MiB` VRAM and runs `5.7×` faster (`0.090 s` vs `0.514 s` standalone, `0.34–0.59 s` in full WS pipeline) than CPU `int8`. Hints raise raw Order-ID exactness (`9.09% -> 45.45%`) while `normalized_exact` peaks at `63.64%` (`7/11`); double-zero digits (`NR-1001` vs `NR-101`) remain a weak point.
- **Kokoro ONNX & `SentenceBuffer`:** `intra_op=4, inter_op=1` remains optimal under mixed CPU load (`1.6275 s` short), while `intra_op=8` gives `1.5035 s` (`-7.6%`) standalone. Clause splitting in `SentenceBuffer` (`first_chunk_max=60`) reduces standalone first-chunk TTS **`6.6×`** (`2.64 s -> 0.40 s`), though longer first clauses in Cond A voice turns push `tts_first_chunk` to `4.19 s` (`87%` of turn start latency).
- **Dynamic Model Switching:** `1.7B <-> 4B` adds `5.48–10.10 s` blocking latency — unsuitable per-turn.

## 3. Open Known Limitations Entering Next Phase (Phase 5.11 / Phase 6)
1. **Kokoro ONNX First-Clause Latency (`~4.19 s` in Cond A):** Primary contributor preventing `< 3.0 s` speech-end-to-playback on longer sentences.
2. **`qwen3:1.7b` Orchestration Edge Cases (`7` reproduced in `failure_diagnosis.json`):** `s7_rag_plus_tool` / `d45` / `h18` (simultaneous RAG+tool turns), `d41` (skipping `calculate` after KB context), `m05` / `m14` (Hindi/Hinglish calculator routing), and `s9_unk_ord_safe` (order hallucination after HTTP tool failure).
3. **WS Inactivity Timeout vs Long TTS Streams (`stability_runner.py` lesson):** Long TTS synthesis pauses server-bound client frames; production `120.0 s` `WS_INACTIVITY_TIMEOUT_SECONDS` handled all `77` turns cleanly, whereas `30.0 s` test overrides caused `inactivity_timeout` while inference held semaphore slots (`capacity_exceeded` / WS cap).
4. **End-User Dashboard UI (Phase 6):** Current frontend is single-page vanilla Playground (`/playground`); multi-page agent builder, KB uploader, tool configurator, and call analytics remain REST-only via `/docs`.
5. **Local Provisioning Note:** User requested standard account setup instructions for `yashgoel.in@gmail.com` via existing CLI (`python -m backend.cli create-user`); public registration remains disabled (`PUBLIC_REGISTRATION_ENABLED=false`).

## 4. Recommended Next Steps
- **Before Phase 6 UI (optional quick win):** Address `s7`/`d45`/`h18`/`s9_unk_ord_safe` prompt/orchestration edge cases and/or tune `SentenceBuffer` clause max length (`60 -> ~40` chars or faster first-phrase prompting) to bring Cond A 1st audio closer to Cond I (`2.04 s`); or evaluate a dedicated *non-Thinking Instruct* `~3B` model (`Qwen2.5-3B-Instruct` or non-thinking GGUF) in a separate authorized benchmark.
- **Proceed to Phase 6:** Full Next.js/React developer dashboard (wrapping existing REST/WS APIs, KB uploads, tool setup, credential vault, session history/traces) and Docker packaging.
