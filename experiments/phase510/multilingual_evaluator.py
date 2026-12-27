"""Task 9 Hindi, Roman Hindi, Hinglish, and Indian locale intelligence evaluator."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any
from uuid import UUID

from backend.models.agent import Agent
from backend.services.agent_orchestrator import orchestrate_agent_turn_sync
from backend.services.llm_service import load_active_agent_snapshot
from experiments.phase58_benchmark import _build_isolated_rag_tool_env
from experiments.phase59_benchmark import _start_northstar_mock, _stop_proc
from experiments.phase510.conversation_evaluator import evaluate_response_assertions
from experiments.phase510.resource_monitor import compute_distribution_stats

DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "hindi_hinglish_18.json"


def run_multilingual_eval(model_id: str) -> dict[str, Any]:
    """Evaluate text-level English, Devanagari Hindi, Roman Hindi, and Hinglish capabilities."""
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    proc, base_url, port = _start_northstar_mock()
    try:
        with tempfile.TemporaryDirectory(prefix="p510_multi_", ignore_cleanup_errors=True) as td:
            env = _build_isolated_rag_tool_env(
                Path(td),
                northstar_url=base_url,
                use_real_vad_stt_tts=False,
            )
            env["settings"].LLM_MODEL = model_id
            env["settings"].HTTP_TOOLS_ALLOWED_PORTS = [port]
            try:
                with env["sf"]() as db:
                    ag = db.get(Agent, UUID(env["agent_id"]))
                    assert ag is not None
                    ag.llm_model = model_id
                    db.commit()
                    snap = load_active_agent_snapshot(db, ag.id, env["settings"], owner_id=ag.owner_id)
                    owner_id = ag.owner_id

                env["manager"].get_llm().warmup()
                rows: list[dict[str, Any]] = []
                for c in cases:
                    t0 = time.perf_counter()
                    outcome = orchestrate_agent_turn_sync(
                        db_bind=env["engine"],
                        owner_id=owner_id,
                        agent=snap,
                        session_id=None,
                        turn_id=f"p510m-{c['id']}",
                        current_user_message=c["msg"],
                        history_messages=c.get("history", []),
                        model_manager=env["manager"],
                        settings=env["settings"],
                    )
                    dur = round(time.perf_counter() - t0, 4)
                    called = [e.tool_name for e in outcome.tool_executions]
                    exp_tools = c.get("exp_tools")
                    tools_ok = True
                    if exp_tools is not None:
                        tools_ok = (
                            set(exp_tools).issubset(set(called)) if exp_tools else len(called) == 0
                        )
                    pending_ok = True
                    if c.get("exp_pending"):
                        pending_ok = len(outcome.pending_confirmations) >= 1

                    assert_ok, fail_reasons = evaluate_response_assertions(outcome.response_text, c)
                    if not tools_ok:
                        fail_reasons.append(f"Tool mismatch: expected={exp_tools} actual={called}")
                    if not pending_ok:
                        fail_reasons.append("Expected pending confirmation was not created.")
                    ok = bool(assert_ok and tools_ok and pending_ok)
                    rows.append({
                        "id": c["id"],
                        "lang": c["lang"],
                        "called": called,
                        "passed": ok,
                        "failures": fail_reasons,
                        "latency_s": dur,
                        "reply_preview": (outcome.response_text or "")[:160],
                    })

                def _rate(langs: tuple[str, ...]) -> float:
                    sub = [r for r in rows if r["lang"] in langs]
                    return round(sum(1 for r in sub if r["passed"]) / len(sub), 4) if sub else 0.0

                return {
                    "model_id": model_id,
                    "stt_tts_voice_limitation": (
                        "Evaluated at text/orchestration layer only. Default Whisper base.en is English-only "
                        "and Kokoro-82M does not provide complete Hindi voice synthesis."
                    ),
                    "total": len(rows),
                    "passed": sum(1 for r in rows if r["passed"]),
                    "overall_pass_rate": _rate(
                        ("english", "hinglish", "hindi_devanagari", "roman_hindi", "mixed")
                    ),
                    "hindi_pass_rate": _rate(("hindi_devanagari", "roman_hindi")),
                    "hinglish_pass_rate": _rate(("hinglish", "mixed")),
                    "latency_stats": compute_distribution_stats([r["latency_s"] for r in rows]),
                    "rows": rows,
                }
            finally:
                env["cleanup"]()
    finally:
        _stop_proc(proc)
