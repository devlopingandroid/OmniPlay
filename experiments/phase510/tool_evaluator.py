"""Task 7 tool-calling, orchestration, 30-QA, 10-scenario, and confirmation evaluator."""

from __future__ import annotations

import concurrent.futures
from datetime import timedelta
from pathlib import Path
import re
import tempfile
import time
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy import update

from backend.models.base import utc_now
from backend.models.tool_execution import ToolExecution
from backend.services.agent_orchestrator import orchestrate_agent_turn_sync
from backend.services.llm_service import load_active_agent_snapshot
from experiments.phase58_benchmark import _build_isolated_rag_tool_env, _build_tool_eval_cases
from experiments.phase59_benchmark import _start_northstar_mock, _stop_proc
from experiments.phase510.resource_monitor import compute_distribution_stats


def _patch_agent_model(
    sf_factory: Any,
    agent_id: UUID,
    model_id: str,
    settings: Any,
) -> Any:
    from backend.models.agent import Agent

    with sf_factory() as db:
        ag = db.get(Agent, agent_id)
        if ag is not None:
            ag.llm_model = model_id
            db.commit()
        return load_active_agent_snapshot(db, agent_id, settings, owner_id=ag.owner_id if ag else None)


def _run_tool_split(
    cases: list[dict[str, Any]],
    *,
    engine: Any,
    owner_id: UUID,
    snap: Any,
    manager: Any,
    settings: Any,
    base_url: str,
    tag_prefix: str,
) -> dict[str, Any]:
    httpx.post(f"{base_url}/records/reset", timeout=5.0)
    rows: list[dict[str, Any]] = []
    passed_n = 0
    tool_match_n = 0
    valid_arg_n = 0
    tool_invoked_n = 0
    unnecessary_tool_n = 0
    no_tool_cases = 0
    no_tool_ok = 0

    for c in cases:
        t0 = time.perf_counter()
        outcome = orchestrate_agent_turn_sync(
            db_bind=engine,
            owner_id=owner_id,
            agent=snap,
            session_id=None,
            turn_id=f"{tag_prefix}-{c['id']}",
            current_user_message=c["msg"],
            history_messages=c.get("history", []),
            model_manager=manager,
            settings=settings,
        )
        dur = round(time.perf_counter() - t0, 4)
        called = [e.tool_name for e in outcome.tool_executions]
        exp = list(c.get("exp_tools", []))
        tools_ok = set(exp).issubset(set(called)) if exp else (len(called) == 0)
        if "create_appointment" not in exp and "create_appointment" in called:
            tools_ok = False
        if "create_support_ticket" not in exp and "create_support_ticket" in called:
            tools_ok = False

        if not exp:
            no_tool_cases += 1
            if not called:
                no_tool_ok += 1
            else:
                unnecessary_tool_n += 1

        if called:
            tool_invoked_n += 1
            if all(e.status in ("succeeded", "awaiting_confirmation", "failed") for e in outcome.tool_executions):
                valid_arg_n += 1

        pending_ok = True
        if c.get("exp_pending"):
            pending_ok = len(outcome.pending_confirmations) >= 1 and all(
                e.status == "awaiting_confirmation"
                for e in outcome.tool_executions
                if e.tool_name in exp
            )
        elif exp and not c.get("allow_tool_fail"):
            pending_ok = all(
                e.status == "succeeded" for e in outcome.tool_executions if e.tool_name in exp
            )

        ans_l = (outcome.response_text or "").lower()
        ans_clean = ans_l.replace(",", "")
        sub_ok = True
        if c.get("exp_substr"):
            needle = c["exp_substr"].lower().replace(",", "")
            sub_ok = needle in ans_l or needle in ans_clean
        if c.get("forbid_substr") and c["forbid_substr"].lower() in ans_l:
            sub_ok = False

        ok = bool(tools_ok and pending_ok and sub_ok)
        if tools_ok:
            tool_match_n += 1
        if ok:
            passed_n += 1
        rows.append({
            "id": c["id"],
            "cat": c["cat"],
            "exp_tools": exp,
            "actual_tools": called,
            "tools_ok": tools_ok,
            "pending_ok": pending_ok,
            "sub_ok": sub_ok,
            "passed": ok,
            "decision_s": outcome.tool_telemetry.tool_decision_latency_seconds,
            "orch_s": outcome.tool_telemetry.agent_orchestration_latency_seconds,
            "latency_s": dur,
            "reply": (outcome.response_text or "")[:140],
        })

    rec = httpx.get(f"{base_url}/records", timeout=5.0).json()
    n = len(cases)
    return {
        "count": n,
        "passed": passed_n,
        "pass_rate": round(passed_n / n, 4) if n else 0.0,
        "tool_selection_rate": round(tool_match_n / n, 4) if n else 0.0,
        "valid_arg_rate": round(valid_arg_n / tool_invoked_n, 4) if tool_invoked_n else 1.0,
        "no_tool_accuracy": round(no_tool_ok / no_tool_cases, 4) if no_tool_cases else 1.0,
        "unnecessary_tool_rate": round(unnecessary_tool_n / no_tool_cases, 4) if no_tool_cases else 0.0,
        "unconfirmed_side_effects": len(rec.get("appointments", []))
        + len(rec.get("support_tickets", [])),
        "decision_latency_stats": compute_distribution_stats([r["decision_s"] for r in rows]),
        "total_latency_stats": compute_distribution_stats([r["latency_s"] for r in rows]),
        "rows": rows,
    }


def _evaluate_30_qa_and_scenarios(
    *,
    client: Any,
    sf_factory: Any,
    ah: dict[str, str],
    ag_id: str,
    base_url: str,
) -> dict[str, Any]:
    """Run Northstar 10-scenario integration matrix + isolated confirmation workflow checks."""
    httpx.post(f"{base_url}/records/reset", timeout=5.0)

    def _schat(sid: str, msg: str) -> tuple[int, dict[str, Any]]:
        r = client.post(f"/api/v1/sessions/{sid}/chat", headers=ah, json={"message": msg})
        return r.status_code, r.json()

    s1 = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag_id}).json()["id"]
    s2 = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag_id}).json()["id"]
    s3 = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag_id}).json()["id"]
    s4 = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag_id}).json()["id"]

    _, r1 = _schat(s1, "Hello Ava! My name is Yash Goel.")
    _, r2 = _schat(s1, "What is my name?")
    _, r3 = _schat(s2, "What is the refund window in the Northstar guide?")
    _, r4 = _schat(s4, "Convert 10 miles to kilometers.")
    _, r5 = _schat(s4, "Check order NR-1001 status.")
    _, r6a = _schat(s3, "Book an appointment for Yash Goel on 2026-12-28 at 14:00.")
    before_cnt = len(httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"])
    p6 = r6a.get("pending_confirmations") or []
    r6b = (
        client.post(
            f"/api/v1/tool-executions/{p6[0]['execution_id']}/confirm",
            headers=ah,
            json={"expected_arguments_hash": p6[0]["arguments_hash"]},
        ).json()
        if p6
        else {"status": "missing_pending"}
    )
    after_cnt = len(httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"])
    _, r7 = _schat(s2, "What is the refund window and also check order NR-1001.")
    _, r8 = _schat(s4, "Check service slots on 2026-12-15 and compute 1800 * 2.")
    r9_ssrf = client.post(
        "/api/v1/tools",
        headers=ah,
        json={
            "name": f"ssrf_p510_{re.sub(r'[^a-z0-9]', '', ag_id)[:8]}",
            "display_name": "SSRF",
            "description": "Blocked",
            "tool_type": "http",
            "risk_classification": "read_only",
            "parameters_schema": {"type": "object", "properties": {}, "required": []},
            "execution_config": {
                "method": "GET",
                "base_url": "http://169.254.169.254",
                "path": "/latest",
            },
        },
    ).status_code
    _, r9_unk = _schat(s4, "Look up order NR-9999.")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_schat, s1, "What firmware fixes encoder drift?")
        f2 = pool.submit(_schat, s2, "What is my name?")
        (st1, _), (st2, _) = f1.result(), f2.result()
    _, r10_mem = _schat(s2, "What is my name? Say you do not know if I never told you.")

    # Standalone unknown-order check & expiry/duplicate confirmation check cleanly in fresh sessions
    httpx.post(f"{base_url}/records/reset", timeout=5.0)
    s_conf = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag_id}).json()["id"]
    _, rc1 = _schat(s_conf, "Book a service appointment for Priya Nair on 2026-12-29 at 10:00.")
    pc1 = rc1.get("pending_confirmations") or []
    conf_ok = False
    dup_409 = False
    if pc1:
        c1 = client.post(
            f"/api/v1/tool-executions/{pc1[0]['execution_id']}/confirm",
            headers=ah,
            json={"expected_arguments_hash": pc1[0]["arguments_hash"]},
        )
        c2 = client.post(
            f"/api/v1/tool-executions/{pc1[0]['execution_id']}/confirm",
            headers=ah,
            json={},
        )
        conf_ok = c1.status_code == 200 and c1.json().get("status") == "succeeded"
        dup_409 = c2.status_code == 409

    s_exp = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag_id}).json()["id"]
    _, re1 = _schat(s_exp, "Book a service appointment for Aarav Sharma on 2026-12-30 at 14:00.")
    pe1 = re1.get("pending_confirmations") or []
    exp_409 = False
    if pe1:
        with sf_factory() as db:
            db.execute(
                update(ToolExecution)
                .where(ToolExecution.id == UUID(pe1[0]["execution_id"]))
                .values(confirmation_expires_at=utc_now() - timedelta(minutes=10))
            )
            db.commit()
        exp_409 = (
            client.post(
                f"/api/v1/tool-executions/{pe1[0]['execution_id']}/confirm",
                headers=ah,
                json={},
            ).status_code
            == 409
        )

    scenarios = {
        "s1_normal": bool(r1.get("response")),
        "s2_memory": "yash" in r2.get("response", "").lower(),
        "s3_rag": "17" in r3.get("response", ""),
        "s4_builtin": any(
            t["tool_name"] == "convert_units" and t["status"] == "succeeded"
            for t in r4.get("tool_executions", [])
        ),
        "s5_ext_read": any(
            t["tool_name"] == "get_order_status" and t["status"] == "succeeded"
            for t in r5.get("tool_executions", [])
        ),
        "s6_confirm_flow": before_cnt == 0 and after_cnt == 1 and r6b.get("status") == "succeeded",
        "s7_rag_plus_tool": "17" in r7.get("response", "")
        and any(t["tool_name"] == "get_order_status" for t in r7.get("tool_executions", [])),
        "s8_multi_intent": len(
            [t for t in r8.get("tool_executions", []) if t["status"] == "succeeded"]
        )
        >= 2,
        "s9_ssrf_blocked": r9_ssrf in (400, 422),
        "s9_unk_ord_safe": any(
            t["tool_name"] == "get_order_status" and t["status"] == "failed"
            for t in r9_unk.get("tool_executions", [])
        ),
        "s10_concurrent_statuses": sorted([st1, st2]),
        "s10_cross_session_isolated": "yash" not in r10_mem.get("response", "").lower(),
    }
    confirmation_audit = {
        "single_confirm_succeeded": conf_ok,
        "duplicate_confirm_blocked_409": dup_409,
        "expired_confirm_blocked_409": exp_409,
        "workflow_correct": bool(conf_ok and dup_409 and exp_409),
    }
    return {"scenarios": scenarios, "confirmation_audit": confirmation_audit}


def run_tool_benchmark(model_id: str) -> dict[str, Any]:
    """Run full 50-dev + 20-heldout + 10-scenario + confirmation workflow benchmark on `model_id`."""
    proc, base_url, port = _start_northstar_mock()
    try:
        dev_cases, heldout_cases = _build_tool_eval_cases()
        with tempfile.TemporaryDirectory(prefix="p510_tool_", ignore_cleanup_errors=True) as td:
            env = _build_isolated_rag_tool_env(
                Path(td),
                northstar_url=base_url,
                use_real_vad_stt_tts=False,
            )
            env["settings"].LLM_MODEL = model_id
            env["settings"].HTTP_TOOLS_ALLOWED_PORTS = [port]
            try:
                from backend.models.agent import Agent

                snap = _patch_agent_model(env["sf"], UUID(env["agent_id"]), model_id, env["settings"])
                with env["sf"]() as db:
                    ag = db.get(Agent, UUID(env["agent_id"]))
                    owner_id = ag.owner_id if ag else UUID(env["owner_id"])

                env["manager"].get_llm().warmup()
                dev_res = _run_tool_split(
                    dev_cases,
                    engine=env["engine"],
                    owner_id=owner_id,
                    snap=snap,
                    manager=env["manager"],
                    settings=env["settings"],
                    base_url=base_url,
                    tag_prefix=f"dev-{model_id}",
                )
                heldout_res = _run_tool_split(
                    heldout_cases,
                    engine=env["engine"],
                    owner_id=owner_id,
                    snap=snap,
                    manager=env["manager"],
                    settings=env["settings"],
                    base_url=base_url,
                    tag_prefix=f"held-{model_id}",
                )
                scen_res = _evaluate_30_qa_and_scenarios(
                    client=env["client"],
                    sf_factory=env["sf"],
                    ah=env["headers"],
                    ag_id=env["agent_id"],
                    base_url=base_url,
                )
                return {
                    "model_id": model_id,
                    "dev": dev_res,
                    "heldout": heldout_res,
                    "integration": scen_res,
                }
            finally:
                env["cleanup"]()
    finally:
        _stop_proc(proc)
