"""Task 8 RAG answer-generation evaluator using frozen retrieved evidence."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any
from uuid import UUID

import httpx

from backend.services.rag_context_builder import (
    build_rag_system_prompt,
    format_knowledge_evidence_block,
)
from backend.services.retrieval_service import retrieve_for_agent_sync
from experiments.phase58_benchmark import _build_isolated_rag_tool_env
from experiments.phase510.conversation_evaluator import evaluate_response_assertions
from experiments.phase510.resource_monitor import compute_distribution_stats

DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "rag_25.json"


def prepare_frozen_rag_evidence() -> list[dict[str, Any]]:
    """Retrieve Northstar evidence once using BGE-small so every LLM sees identical chunks."""
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="p510_ragprep_", ignore_cleanup_errors=True) as td:
        env = _build_isolated_rag_tool_env(Path(td), use_real_vad_stt_tts=False)
        try:
            owner_id = UUID(env["owner_id"])
            agent_id = UUID(env["agent_id"])
            prepared: list[dict[str, Any]] = []
            with env["sf"]() as db:
                for case in cases:
                    ret = retrieve_for_agent_sync(
                        db,
                        owner_id=owner_id,
                        agent_id=agent_id,
                        query=case["msg"],
                        model_manager=env["manager"],
                        settings=env["settings"],
                        top_k=3,
                        min_similarity=env["settings"].RETRIEVAL_SIMILARITY_THRESHOLD,
                    )
                    formatted = format_knowledge_evidence_block(
                        ret.chunks,
                        max_tokens=700,
                        empty_status_note="No relevant passages matched the user's question.",
                    )
                    prepared.append({
                        **case,
                        "chunk_count": len(formatted.included_chunks),
                        "evidence_block": formatted.evidence_message,
                        "retrieval_s": ret.total_retrieval_latency_seconds,
                    })
            return prepared
        finally:
            env["cleanup"]()


def run_rag_answer_eval(
    model_id: str,
    *,
    frozen_cases: list[dict[str, Any]],
    think_supported: bool,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Evaluate answer generation on identical frozen retrieved passages cleanly."""
    client = httpx.Client(timeout=60.0, trust_env=False)
    url = f"{base_url.rstrip('/')}/api/chat"
    rows: list[dict[str, Any]] = []
    passed = 0
    unans_total = 0
    unans_ok = 0

    try:
        for case in frozen_cases:
            sys_prompt = build_rag_system_prompt(
                "You are Ava, the Northstar Robotics voice assistant.",
                policy=case.get("policy", "knowledge_only"),
                has_knowledge_turn=True,
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "system", "content": case["evidence_block"]},
            ]
            for h in case.get("history", []):
                messages.append(dict(h))
            messages.append({"role": "user", "content": case["msg"]})

            payload: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "stream": False,
                "keep_alive": "15m",
                "options": {
                    "temperature": 0.1,
                    "num_predict": 160,
                    "num_ctx": 2048,
                },
            }
            if think_supported:
                payload["think"] = False

            t0 = time.perf_counter()
            reply = ""
            eval_tokens = 0
            try:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                reply = str((data.get("message") or {}).get("content") or "").strip()
                eval_tokens = int(data.get("eval_count") or 0)
                ok, fail_reasons = evaluate_response_assertions(reply, case)
            except Exception as exc:
                ok = False
                fail_reasons = [f"Error: {exc}"]
            dur = round(time.perf_counter() - t0, 4)

            if case.get("cat") in ("missing_knowledge", "irrelevant"):
                unans_total += 1
                if ok:
                    unans_ok += 1
            if ok:
                passed += 1

            rows.append({
                "id": case["id"],
                "cat": case["cat"],
                "chunk_count": case["chunk_count"],
                "passed": ok,
                "failures": fail_reasons,
                "latency_s": dur,
                "tokens": eval_tokens,
                "reply_preview": reply[:160],
            })

        n = len(frozen_cases)
        return {
            "model_id": model_id,
            "total": n,
            "passed": passed,
            "accuracy_rate": round(passed / n, 4) if n else 0.0,
            "unknown_rejection_rate": round(unans_ok / unans_total, 4) if unans_total else 1.0,
            "latency_stats": compute_distribution_stats([r["latency_s"] for r in rows]),
            "rows": rows,
        }
    finally:
        client.close()
