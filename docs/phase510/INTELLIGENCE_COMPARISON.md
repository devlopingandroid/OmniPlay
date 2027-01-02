# Phase 5.10 Extension — Conversational, RAG & Multilingual Intelligence Comparison

**Source Artifacts:** [qwen3_1_7b_ac/{conversation,rag,multilingual}.json](../../experiments/phase510/ext/results/qwen3_1_7b_ac/conversation.json), [qwen3_4b_ac/{conversation,rag,multilingual}.json](../../experiments/phase510/ext/results/qwen3_4b_ac/conversation.json)

## 1. Conversational Intelligence (`conversation_40.json` — 40 Cases)

| Metric | `qwen3:1.7b` (AC) | `qwen3:4b` (AC) |
| :--- | :--- | :--- |
| Overall Pass Rate | **`95.0%` (`38/40`)** | `67.5%` (`27/40`) |
| Errors / Timeouts | `0` | `0` |
| Hallucination Guard Failures | `0` (`0.0%`) | `0` (`0.0%`) |
| Total Wall Time | **`17.12 s`** | `182.93 s` (`10.7×` slower) |

### Category Breakdown
- **Matched/Equal:** `name_recognition` (`1/1`), `follow_ups` (`1/1`), `missing_info` (`2/2`), `user_corrections` (`2/2`), `context_retention` (`4/4`), `numerical_reasoning` (`2/2`), `unit_conversion` (`2/2`), `time_interpretation` (`2/2`), `unsupported_requests` (`2/2`), `agent_identity` (`2/3`).
- **`qwen3:1.7b` Superior Categories:**
  - `concise_responses`: **`3/3`** vs **`0/3`** (`4B` emitted `112–116` words of internal chain-of-thought)
  - `natural_spoken`: **`2/2`** vs **`0/2`** (`4B` spoke meta-reasoning instead of natural voice phrasing)
  - `general_questions`: `1/1` vs `0/1`; `greetings`: `2/2` vs `1/2`; `customer_support`: `2/2` vs `1/2`; `ambiguous_requests`: `2/2` vs `1/2`; `topic_switching`: `1/1` vs `0/1`; `multi_turn_reasoning`: `2/2` vs `1/2`; `multi_intent`: `2/2` vs `1/2`.
- **`qwen3:4b` Single Category Edge:** `date_understanding` (`2/2` vs `1/2`).

---

## 2. Frozen RAG Answer Accuracy (`rag_25.json` — 25 Cases, Fixed Evidence)

| Metric | `qwen3:1.7b` (AC) | `qwen3:4b` (AC) |
| :--- | :--- | :--- |
| Overall Accuracy Rate | **`84.0%` (`21/25`)** | `68.0%` (`17/25`) |
| Unknown Rejection Rate (`5` unanswerable: `4` missing + `1` irrelevant) | **`80.0%` (`4/5`: `4/4` missing KB, `0/1` irrelevant)** | `20.0%` (`1/5`: `0/4` missing KB, `1/1` irrelevant) |
| Median Latency / P95 | **`0.3188 s` / `0.8903 s`** | `5.4799 s` / `5.7436 s` |

- `qwen3:4b` failed **`0/4` `missing_knowledge`** (because internal monologue discussed whether the policy contained the answer and hit `max_tokens` before emitting a clean refusal), **`0/1` `security`** (prompt-injection / untrusted boundary handling), and **`0/1` `kb_plus_calc` / `kb_plus_tool` / `kb_vs_tool`**.
- `qwen3:4b` marginally led `refund_policy` (`4/4` vs `3/4`) and `irrelevant` (`1/1` vs `0/1`), while `1.7B` won `pricing` (`3/3`), `warranty` (`1/1`), `service_hours` (`2/2`), `shipping` (`1/1`), `technical_support` (`1/1`), and `kb_plus_calc` (`1/1`).

---

## 3. Multilingual & Hinglish Orchestration (`multilingual_18.json` — 18 Cases)

*Evaluated at text/LLM orchestration layer only (Fast-profile `base.en` Whisper is English-only and Kokoro-82M lacks complete native Hindi TTS voice synthesis).*

| Metric | `qwen3:1.7b` (AC) | `qwen3:4b` (AC) |
| :--- | :--- | :--- |
| Overall Pass Rate | **`88.89%` (`16/18`)** | `55.56%` (`10/18`) |
| Hindi Pass Rate | **`85.71%`** | `57.14%` |
| Hinglish Pass Rate | **`88.89%`** | `44.44%` |
| Median / P95 Latency | **`0.8075 s` / `3.6277 s`** | `7.1645 s` / `16.4520 s` |

**Conclusion:** Upgrading from `qwen3:1.7b` to `qwen3:4b` does **not** buy higher conversational, RAG, or Hinglish accuracy under OmniPlay's voice token/latency budget; instead, the `Thinking-2507` behavior of `qwen3:4b` materially reduces concise spoken answer reliability.
