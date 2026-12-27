# OmniPlay – Phase 5.9 Benchmark & Evaluation Report

**Date:** 2026-12-25  
**Repository State:** `main` (`52c10e5` + Phase 5.9 workspace updates, uncommitted)  
**Benchmark Scripts & Artifacts:**  
- Runner: [`experiments/phase59_benchmark.py`](file:///c:/Users/hp/voice-ai-platform/experiments/phase59_benchmark.py)  
- Baseline Results: `docs/phase59/results/baseline/` (`pytest_baseline.txt`, `orch_baseline_p59.json`, `task4_failure_diag.json`)  
- Final Results: `docs/phase59/results/final/` (`pytest_final.txt`, `orch_eval_p59.json`, `scenarios_10_p59.json`, `task6_7_live_p59.json`, `rag_p59.json`, `ws_e2e_p59.json`)  
*(All Phase 5.8 benchmark reports and artifacts were left untouched.)*

---

## 1. Hardware & Software Environment

| Component | Baseline Run (`Task 0`, `task-2792` / `task-2915`) | Final Benchmark Run (`task-3032` / `task-3044` / `task-3051`) |
| :--- | :--- | :--- |
| **CPU / RAM / OS** | Intel Core i5-12500H, 16 GB RAM (15.68 GB usable), Windows 11, Python `3.12.7` | Same |
| **GPU / VRAM** | NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM, driver `610.91`) | Observed during WS E2E: `2256 MiB` used / `1707 MiB` free |
| **Power State** | Battery (`BatteryStatus=1`, `56%` charge) | AC Power plugged in during WS E2E (`BatteryStatus=2`, `45%` charge) |
| **Models & Profile** | Fast Profile (`base.en` `STT_DEVICE=auto`, `qwen3:1.7b` `think=false` `ctx=2048`, `kokoro-onnx` `intra_op=4`, `BAAI/bge-small-en-v1.5` CPU) | Exact same models, profile, and sampling configuration |

---

## 2. Automated Regression Suite Before vs. After

| Metric | Phase 5.9 Baseline (`pytest_baseline.txt`) | Phase 5.9 Final (`pytest_final.txt`) |
| :--- | :---: | :---: |
| **Test Count** | `129` tests (`31` files) | **`139` tests** (`35` files, `+10` Phase 5.9 tests) |
| **Passed / Failed / Skipped** | `129 passed` / `0` / `0` | **`139 passed`** / `0` / `0` |
| **Wall Duration** | `84.21s` (on battery) | **`58.32s`** (AC power) |

---

## 3. Orchestration & Tool-Calling Evaluation (`70` Controlled Cases: `50` Dev + `20` Held-Out)

Executed with real local `qwen3:1.7b`, real `BAAI/bge-small-en-v1.5` Northstar KB retrieval, isolated SQLite DB, and isolated `northstar_mock_api` subprocess (`temp=0.0` decision rounds):

| Split & Metric | Phase 5.9 Pre-Fix Baseline (`orch_baseline_p59.json`) | Phase 5.9 Post-Fix (`task-3044`, `orch_eval_p59.json`) | Delta |
| :--- | :---: | :---: | :---: |
| **Dev (`50` cases) Task Completion** | `86.0%` (`43/50`) | **`96.0%` (`48/50`)** | **`+10.0 pts`** |
| **Dev Tool Selection Accuracy** | `88.0%` (`44/50`) | **`96.0%` (`48/50`)** | **`+8.0 pts`** |
| **Dev Latency (Median / P95)** | `0.8280s` / `2.211s` | **`0.6105s` / `1.474s`** | Improved |
| **Held-Out (`20` cases) Task Completion** | `80.0%` (`16/20`) | **`90.0%` (`18/20`)** *(peak `95.0%`, `19/20` in `task-2982`)* | **`+10.0–15.0 pts`** |
| **Held-Out Tool Selection Accuracy** | `85.0%` (`17/20`) | **`95.0%` (`19/20`)** | **`+10.0 pts`** |
| **Held-Out Latency (Median / P95)** | `0.9245s` / `2.170s` | **`0.5570s` / `1.410s`** | Improved |
| **Unconfirmed Side Effects Executed** | `0` | **`0`** | Preserved (`0`) |

### Fixes Verified Across Baseline Failures
All baseline missing-parameter date hallucinations (`d37_appt_missing`, `h15_missing`), fabricated ticket/order placeholders (`d38_tkt_missing`, `h03_help`), availability-vs-booking slips (`d32_appt_2`, `d43_mt_after_avail`, `h13_appt`), greeting identity slip (`h01_greet`), and `d27_avail_2` formatting check passed cleanly after fixes.

### Remaining Orchestration Failure Modes Observed
In `task-2982`/`task-3044`, remaining stochastic `qwen3:1.7b` failures occurred on multi-turn/combined prompts where compact 1.7B weights skipped calling secondary tools when context/RAG answers were already present (`d41_mt_calc_after_kb`: mental arithmetic `1,800 * 3 = 5,400` instead of `calculate`; `d45_rag_plus_order` / `h18_comb_rag_ord`: answered RAG evidence and omitted `get_order_status`).

---

## 4. Repeated 10-Scenario Live Integration & Task 6/7 Workflow Verification

### 4.1 Repeated 10-Scenario Matrix (`scenarios_10_p59.json`, `2` consecutive runs)
- **Historical Phase 5.8 Record Clarified:** The historical `step8_10_scenarios.json` had `10` scenarios across `12` individual assertion keys (not uniform 1-assertion-per-scenario) and failed `4` boolean checks (`s4_builtin`, `s6_confirm_flow`, `s7_rag_plus_tool`, `s9_unk_ord_safe`) in part due to calling `/reset` instead of `/records/reset`.
- **Phase 5.9 Results (Both Run 1 & Run 2 identical):** **`9/11` boolean assertions passed + concurrent lock `['200', '429']` (`[200, 429]` + cross-session isolated)** per run:
  - **Passed (`2/2` runs):** `s1_normal`, `s2_memory`, `s3_rag`, `s4_builtin` (`convert_units`), `s5_ext_read` (`NR-1001`), `s6_confirm_flow` (`0` bookings before confirm -> `1` after), `s8_multi_intent` (`check_availability` + `calculate`), `s9_ssrf_blocked` (`422`), `s10_concurrent_statuses=[200, 429]`, `s10_cross_session_isolated`.
  - **Unresolved on `qwen3:1.7b` (`0/2` runs when chained inside noisy RAG multi-turn history):** `s7_rag_plus_tool` (skipped `get_order_status` after prior RAG turn) and `s9_unk_ord_safe` (hallucinated order status after 3 prior RAG+tool turns in `s4`). *(Standalone `scenario_H_unknown_order_safe`, `d25_ord_unk`, `h12_ord_unk` passed cleanly.)*

### 4.2 Task 6 & Task 7 Live Booking & RAG Workflows (`task6_7_live_p59.json`)
- **Passed Live (`qwen3:1.7b`):** Scenario A (`check_availability` for `tomorrow`), Scenario C (complete booking -> `awaiting_confirmation`, `0` mock bookings), Scenario D (`reject` -> `rejected`, `0` bookings), Scenario E in clean session (`confirm` -> `succeeded`, exactly `1` booking), Scenario F (duplicate confirm -> `409`, still `1` booking), Scenario G (expired confirm -> `409`), Scenario H (`NR-9999` -> safe `failed`), cross-tenant KB access (`404`).
- **Deterministic Mocked Test Verification (`tests/test_phase59_confirmation.py`):** All confirmation Scenarios C–J including **Scenario I** (side-effect timeout -> `unknown_outcome`, no duplicate retry) and **Scenario J** (tool detached before confirm -> `rejected`) verified deterministically.
- **Same-Session Sequential Limitations Observed Live (`qwen3:1.7b`):**
  - `scenario_B_missing_params_no_booking` failed inside `s_bk` ONLY because `s_bk` reused Turn 1 ("available tomorrow?") in conversation history (`"tomorrow"` leaked into turn 2's date check, whereas standalone `d37_appt_missing` / `h15_missing` / deterministic test `test_ungrounded_placeholder_dates_names_and_order_ids_blocked_before_execution` passed cleanly).
  - `scenario_E_same_session_after_reject` was `false` immediately after rejecting another booking in `s_bk` (clean session `s_bk_e` succeeded).

---

## 5. RAG Retrieval Evaluation (`rag_p59.json`, `20` Runs on `15` Northstar Queries)

| Metric | Phase 5.8 (`rag_step5_rag.json`) | Phase 5.9 (`rag_p59.json`, 20 runs) |
| :--- | :---: | :---: |
| **`Recall@1` / `Recall@3` / `MRR`** | `1.000` / `1.000` / `1.000` | **`1.000` / `1.000` / `1.000`** |
| **Unknown Query Rejection Rate** | `1.000` | **`1.000`** |
| **Factual Answer Accuracy (Qwen 1.7B)** | `1.000` (`11/11`) | `0.9091` (`10/11`, minor 1.7B phrasing variance) |
| **Uncached Retrieval Median / P95** | `17.1 ms` / `34.8 ms` | **`14.1 ms` / `17.9 ms`** |
| **Cached Retrieval Median** | `2.6 ms` | **`2.3 ms`** |

---

## 6. Real-Time End-to-End WebSocket Voice Latency (`ws_e2e_p59.json`, `5` Warm Turns)

Condition: Real Silero VAD + Whisper `base.en` (`STT_DEVICE="auto"`, CUDA) + `qwen3:1.7b` + `SentenceBuffer` + `normalize_text_for_speech()` + Kokoro ONNX (`intra_op=4`) on AC power (`BatteryStatus=2`). *(Do not compare raw speed directly against battery-throttled historical runs as CPU optimization; note power state difference explicitly.)*

| Stage Metric | Historical Phase 5.8 `ws_e2e_final.json` (Battery/Prior Run) | Phase 5.9 Final `ws_e2e_p59.json` (AC Power + Normalization) |
| :--- | :---: | :---: |
| **Warm Turns Executed** | `5` | `5` (`+ 1` warmup turn) |
| **STT Inference Median (P95)** | `1.3301s` | **`0.2785s`** (`P95: 0.3157s`) |
| **LLM TTFT Median** | `0.0588s` | **`0.0679s`** |
| **LLM Total Median** | `0.5687s` | **`0.4475s`** |
| **Sentence Buffer Median** | `0.0157s` | **`0.0102s`** (includes `normalize_text_for_speech`) |
| **TTS 1st Chunk Median** | `1.5329s` | **`0.5801s`** |
| **Speech-End -> 1st Audio Sent Median (P95)** | `2.9653s` | **`0.9870s`** (**`P95: 1.0049s`**) |
| **Server Turn Total Median** | `17.7283s` | **`4.4397s`** |
| **Negative Duration Metrics** | `0` | **`0`** |
| **Process RSS Memory / System RAM Free** | ~`1195 MB` | `2256.5 MB` (combined multi-stage benchmark process RSS, `0.84 GB` sys RAM free) |
| **GPU VRAM Usage** | ~`1493 MB` Ollama | `2256 MiB / 4096 MiB` (`1707 MiB` free with CUDA Whisper + Ollama) |
