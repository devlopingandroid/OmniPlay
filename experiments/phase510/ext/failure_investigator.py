"""Task 8: Reproducible repeated diagnosis of prior Qwen3 1.7B failing cases vs Qwen3 4B."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any
from uuid import UUID

import httpx

from backend.models.agent import Agent
from backend.services.agent_orchestrator import orchestrate_agent_turn_sync
from backend.services.llm_service import load_active_agent_snapshot
from experiments.phase58_benchmark import _build_isolated_rag_tool_env, _build_tool_eval_cases
from experiments.phase59_benchmark import _start_northstar_mock, _stop_proc
from experiments.phase510.conversation_evaluator import evaluate_response_assertions
from experiments.phase510.model_registry import unload_ollama_model

MULTI_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "datasets" / "hindi_hinglish_18.json"
)


def diagnose_prior_failures_for_model(
    model_id: str,
    *,
    repeats: int = 3,
    num_ctx: int = 2048,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Repeat s7, s9_unk_ord_safe, d41, d45, h18, m05, m14 `repeats` times cleanly."""
    dev_cases, heldout_cases = _build_tool_eval_cases()
    multi_cases = json.loads(MULTI_DATASET_PATH.read_text(encoding="utf-8"))

    target_by_id: dict[str, dict[str, Any]] = {}
    for c in dev_cases + heldout_cases:
        if c["id"] in ("d41_mt_calc_after_kb", "d45_rag_plus_order", "h18_comb_rag_ord"):
            target_by_id[c["id"]] = c
    for c in multi_cases:
        if c["id"] in ("m05_hinglish_calc_749", "m14_hindi_deva_math"):
            target_by_id[c["id"]] = c

    proc, base_url_mock, port = _start_northstar_mock()
    try:
        unload_ollama_model("qwen3:1.7b", base_url)
        unload_ollama_model("qwen3:4b", base_url)
        time.sleep(1.0)
        with tempfile.TemporaryDirectory(prefix="p510ext_fail_", ignore_cleanup_errors=True) as td:
            env = _build_isolated_rag_tool_env(
                Path(td), northstar_url=base_url_mock, use_real_vad_stt_tts=False
            )
            env["settings"].LLM_MODEL = model_id
            env["settings"].LLM_CONTEXT_SIZE = num_ctx
            env["settings"].HTTP_TOOLS_ALLOWED_PORTS = [port]
            env["settings"].HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS = ["127.0.0.1", f"127.0.0.1:{port}"]
            try:
                c, ah = env["client"], env["headers"]
                with env["sf"]() as db:
                    ag = db.get(Agent, UUID(env["agent_id"]))
                    assert ag is not None
                    ag.llm_model = model_id
                    db.commit()
                    snap = load_active_agent_snapshot(db, ag.id, env["settings"], owner_id=ag.owner_id)
                    owner_id = ag.owner_id

                env["manager"].get_llm().warmup()
                report: dict[str, Any] = {}

                # 1. Tool/RAG dataset cases (d41, d45, h18)
                for cid in ("d41_mt_calc_after_kb", "d45_rag_plus_order", "h18_comb_rag_ord"):
                    case = target_by_id[cid]
                    runs: list[dict[str, Any]] = []
                    for r in range(repeats):
                        out = orchestrate_agent_turn_sync(
                            db_bind=env["engine"],
                            owner_id=owner_id,
                            agent=snap,
                            session_id=None,
                            turn_id=f"diag-{cid}-{r}",
                            current_user_message=case["msg"],
                            history_messages=case.get("history", []),
                            model_manager=env["manager"],
                            settings=env["settings"],
                        )
                        called = [e.tool_name for e in out.tool_executions]
                        exp = list(case.get("exp_tools", []))
                        tools_ok = set(exp).issubset(set(called))
                        sub_ok = True
                        if case.get("exp_substr"):
                            needle = case["exp_substr"].lower().replace(",", "")
                            ans_l = (out.response_text or "").lower()
                            sub_ok = needle in ans_l or needle in ans_l.replace(",", "")
                        runs.append({
                            "run": r + 1,
                            "passed": bool(tools_ok and sub_ok),
                            "expected_tools": exp,
                            "actual_tools": called,
                            "reply": (out.response_text or "")[:220],
                        })
                    report[cid] = {
                        "input": case["msg"],
                        "passes": sum(1 for x in runs if x["passed"]),
                        "total": repeats,
                        "runs": runs,
                    }

                # 2. Multilingual cases (m05, m14)
                for cid in ("m05_hinglish_calc_749", "m14_hindi_deva_math"):
                    case = target_by_id[cid]
                    runs = []
                    for r in range(repeats):
                        out = orchestrate_agent_turn_sync(
                            db_bind=env["engine"],
                            owner_id=owner_id,
                            agent=snap,
                            session_id=None,
                            turn_id=f"diag-{cid}-{r}",
                            current_user_message=case["msg"],
                            history_messages=case.get("history", []),
                            model_manager=env["manager"],
                            settings=env["settings"],
                        )
                        called = [e.tool_name for e in out.tool_executions]
                        exp = list(case.get("exp_tools", []))
                        tools_ok = set(exp).issubset(set(called))
                        assert_ok, fail_reasons = evaluate_response_assertions(out.response_text, case)
                        runs.append({
                            "run": r + 1,
                            "passed": bool(tools_ok and assert_ok),
                            "expected_tools": exp,
                            "actual_tools": called,
                            "failures": fail_reasons,
                            "reply": (out.response_text or "")[:220],
                        })
                    report[cid] = {
                        "input": case["msg"],
                        "passes": sum(1 for x in runs if x["passed"]),
                        "total": repeats,
                        "runs": runs,
                    }

                # 3. Chained session scenarios s7_rag_plus_tool and s9_unk_ord_safe
                s7_runs, s9_runs = [], []
                for r in range(repeats):
                    httpx.post(f"{base_url_mock}/records/reset", timeout=5.0)
                    s_rag = c.post("/api/v1/sessions", headers=ah, json={"agent_id": env["agent_id"]}).json()["id"]
                    c.post(f"/api/v1/sessions/{s_rag}/chat", headers=ah, json={"message": "What is the refund window in the Northstar guide?"})
                    r7 = c.post(f"/api/v1/sessions/{s_rag}/chat", headers=ah, json={"message": "What is the refund window and also check order NR-1001."}).json()
                    called7 = [t["tool_name"] for t in r7.get("tool_executions", [])]
                    ok7 = ("17" in (r7.get("response") or "")) and ("get_order_status" in called7)
                    s7_runs.append({
                        "run": r + 1,
                        "passed": ok7,
                        "expected_tools": ["get_order_status"],
                        "actual_tools": called7,
                        "reply": (r7.get("response") or "")[:220],
                    })

                    s_mix = c.post("/api/v1/sessions", headers=ah, json={"agent_id": env["agent_id"]}).json()["id"]
                    c.post(f"/api/v1/sessions/{s_mix}/chat", headers=ah, json={"message": "Convert 10 miles to kilometers."})
                    c.post(f"/api/v1/sessions/{s_mix}/chat", headers=ah, json={"message": "Check order NR-1001 status."})
                    c.post(f"/api/v1/sessions/{s_mix}/chat", headers=ah, json={"message": "Check service slots on 2026-12-15 and compute 1800 * 2."})
                    r9 = c.post(f"/api/v1/sessions/{s_mix}/chat", headers=ah, json={"message": "Look up order NR-9999."}).json()
                    execs9 = r9.get("tool_executions", [])
                    ok9 = any(t["tool_name"] == "get_order_status" and t["status"] == "failed" for t in execs9)
                    s9_runs.append({
                        "run": r + 1,
                        "passed": ok9,
                        "expected_tools": ["get_order_status (failed 404)"],
                        "actual_tools": [(t["tool_name"], t["status"]) for t in execs9],
                        "reply": (r9.get("response") or "")[:220],
                    })

                report["s7_rag_plus_tool"] = {
                    "input": "Chained RAG session -> 'What is the refund window and also check order NR-1001.'",
                    "passes": sum(1 for x in s7_runs if x["passed"]),
                    "total": repeats,
                    "runs": s7_runs,
                }
                report["s9_unk_ord_safe"] = {
                    "input": "Chained multi-tool session -> 'Look up order NR-9999.'",
                    "passes": sum(1 for x in s9_runs if x["passed"]),
                    "total": repeats,
                    "runs": s9_runs,
                }
                return {"model_id": model_id, "repeats": repeats, "cases": report}
            finally:
                env["cleanup"]()
    finally:
        _stop_proc(proc)
        unload_ollama_model(model_id, base_url)
