# Phase 5.10 Extension — Tool Calling & Security Comparison (`1.7B` vs `4B`)

**Source Artifacts:** [qwen3_1_7b_ac/tool_calling.json](../../experiments/phase510/ext/results/qwen3_1_7b_ac/tool_calling.json), [qwen3_4b_ac/tool_calling.json](../../experiments/phase510/ext/results/qwen3_4b_ac/tool_calling.json), [qwen3_1_7b_ac/failure_diagnosis.json](../../experiments/phase510/ext/results/qwen3_1_7b_ac/failure_diagnosis.json), [qwen3_4b_ac/failure_diagnosis.json](../../experiments/phase510/ext/results/qwen3_4b_ac/failure_diagnosis.json)

## 1. Benchmark Metrics (`50` Dev + `20` Heldout + `10` Integration Scenarios)

| Metric | `qwen3:1.7b` (AC) | `qwen3:4b` (AC) | Delta (`4B` vs `1.7B`) |
| :--- | :--- | :--- | :--- |
| **Dev Pass Rate (`50`)** | **`96.0%` (`48/50`)** | `38.0%` (`19/50`) | `-58.0 pts` |
| Dev Tool Selection / Valid Args | `96.0%` / `100.0%` | `38.0%` / `100.0%` | `-58.0 pts` / `0` |
| Dev No-Tool Acc / Unnecessary Tool | `100.0%` / `0.0%` | `100.0%` / `0.0%` | Equal |
| Dev Decision Latency Med / P95 | **`0.4039 s` / `0.6537 s`** | `6.9628 s` / `7.1895 s` | **`17.2×` slower** |
| **Heldout Pass Rate (`20`)** | **`90.0%` (`18/20`)** | `45.0%` (`9/20`) | `-45.0 pts` |
| Heldout Tool Selection / Valid Args | **`95.0%`** / `100.0%` | `45.0%` / `100.0%` | `-50.0 pts` |
| Heldout Decision Latency Med / P95 | **`0.3836 s` / `0.5509 s`** | `6.9557 s` / `7.0907 s` | **`18.1×` slower** |
| **Blended Tool Selection (`50/50` split)** | **`95.5%`** *(0.5×0.96 + 0.5×0.95; sample-weighted `67/70` = `95.71%`)* | `41.5%` *(0.5×0.38 + 0.5×0.45; sample-weighted `28/70` = `40.00%`)* | `-54.0` pts blended (`-55.71` weighted) |
| **Blended Task Completion (`0.35/0.40/0.25`)** | **`90.43%`** | `43.80%` | `-46.63` pts |
| Unconfirmed Side Effects | **`0`** | **`0`** | Enforced by backend |
| Integration Pass Rate (`s1..s10`) | `8/10` (`s1..s6, s8, s9_ssrf, s10`) | `4/10` (`s1, s2, s3, s9_ssrf, s10`) | `-4` core flows |
| Confirmation Workflow Audit | **`workflow_correct = True`** | **`workflow_correct = False`** | Regression (`s6` failed) |

### Breakdown by Category (`Dev` / `Heldout`)
- **`qwen3:1.7b`:** `builtin` `8/8` / `3/3`, `external_read` `9/9` / `4/4`, `side_effect` `8/8` / `3/3`, `memory` `5/5` / `2/2`, `normal_chat` `8/8` / `2/3`, `combined` `5/6` / `2/3`, `multi_turn` `5/6` / `2/2`.
- **`qwen3:4b`:** `builtin` **`0/8` / `0/3`**, `external_read` `1/9` / `2/4`, `side_effect` `2/8` / `1/3`, `multi_turn` `1/6` / `0/2`, `combined` `2/6` / `1/3`, `memory` `5/5` / `2/2`, `normal_chat` `8/8` / `3/3`.

---

## 2. Failure Diagnosis of Prior Known Edge Cases (`3` Repeats Each)

Both models failed **`0/3`** on the 7 targeted edge cases in `failure_diagnosis.json`, for **distinct architectural reasons**:

1. **`qwen3:1.7b` Failure Mechanisms (`3` distinct causes):**
   - `d41_mt_calc_after_kb` (`0/3`, `tools=[]`): When KB pricing context (`INR 1,800`) already existed in chat history, `1.7B` performed mental math (`"3 multiplied by INR 1,800 = INR 5,400"`) instead of invoking `calculate`.
   - `d45_rag_plus_order`, `h18_comb_rag_ord`, `s7_rag_plus_tool` (`0/3`, `tools=[]`): Under hybrid RAG+Tool mode, when KB context chunks are injected first, small `1.7B` answers the RAG portion (or states `"no available information"` for order status) without triggering the second `get_order_status` tool round.
   - `m05_hinglish_calc_749`, `m14_hindi_deva_math` (`0/3`, `tools=[]`): For Hindi/Hinglish arithmetic prompts, `1.7B` writes step-by-step math directly (including LaTeX in `m14`) instead of calling `calculate`.
   - `s9_unk_ord_safe` (`0/3`, hallucination): In the integration prompt asking about unknown `NR-9999` after failed/HTTP-error tool response or context confusion, `1.7B` replied `"Shipped... 2 business days"` rather than stating unknown/unavailable.

2. **`qwen3:4b` Failure Mechanism (Systematic `Thinking-2507` Regressions):**
   - `qwen3:4b` scored **`0/8` on builtin tools** and **`0/3` across all 7 diagnostic cases** simply because it emitted plain-text internal monologue (`"Okay, let's break this down..."`, `"The tools provided in..."`) filling the token budget (`~7.0 s`) without outputting structured Ollama `tool_calls`.
   - Crucially, **zero unconfirmed side effects executed** under either model (`unconfirmed_side_effects=0`) because OmniPlay's backend tool executor and confirmation state machine enforce authorization independently of LLM compliance. (`qwen3:4b`'s `unauthorized_executions=1` flag in `scoring.py` was solely triggered by `workflow_correct=False` when `4B` failed to initiate `create_appointment` during `s6_confirm_flow`.)
