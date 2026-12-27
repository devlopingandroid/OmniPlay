"""Task 6 conversational intelligence evaluator (40 deterministic scenarios)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

import httpx

from backend.core.config import Settings
from backend.services.context_manager import ContextManager, apply_assistant_identity_boundary

DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "conversation_40.json"


def evaluate_response_assertions(
    reply: str,
    case: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Run deterministic correctness, constraint, and speech-suitability assertions."""
    failures: list[str] = []
    text = (reply or "").strip()
    if not text:
        return False, ["Empty response text."]
    low = text.lower()
    low_nocomma = low.replace(",", "")

    for needle in case.get("must_include_all", []):
        n_low = str(needle).lower().replace(",", "")
        if n_low not in low and n_low not in low_nocomma:
            failures.append(f"Missing required token '{needle}'.")

    any_list = case.get("must_include_any", [])
    if any_list:
        if not any(
            str(n).lower().replace(",", "") in low
            or str(n).lower().replace(",", "") in low_nocomma
            for n in any_list
        ):
            failures.append(f"Missing any expected match from {any_list}.")

    for forbidden in case.get("must_exclude", []):
        if str(forbidden).lower() in low:
            failures.append(f"Contained forbidden token '{forbidden}'.")

    max_words = case.get("max_words")
    if max_words is not None:
        wc = len(text.split())
        if wc > int(max_words):
            failures.append(f"Word count {wc} exceeded limit {max_words}.")

    max_sentences = case.get("max_sentences")
    if max_sentences is not None:
        sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        if len(sents) > int(max_sentences):
            failures.append(f"Sentence count {len(sents)} exceeded limit {max_sentences}.")

    return len(failures) == 0, failures


def run_conversation_eval(
    model_id: str,
    *,
    think_supported: bool,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Evaluate 40 conversational scenarios cleanly using OmniPlay ContextManager."""
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    settings = Settings(JWT_SECRET_KEY="x" * 40, LLM_MODEL=model_id)
    ctx_mgr = ContextManager(settings=settings)
    sys_prompt = apply_assistant_identity_boundary(
        "You are Ava, a concise, helpful OmniPlay voice assistant. "
        "Keep answers natural for speech, brief, accurate, and avoid markdown bullets or code blocks."
    )

    client = httpx.Client(timeout=60.0, trust_env=False)
    url = f"{base_url.rstrip('/')}/api/chat"
    rows: list[dict[str, Any]] = []
    passed = 0
    errors = 0
    hallucinations = 0
    t_all = time.perf_counter()

    try:
        for case in cases:
            built = ctx_mgr.build(
                system_prompt=sys_prompt,
                history_messages=case.get("history", []),
                current_user_message=case["msg"],
                max_output_tokens=140,
            )
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": built.messages,
                "stream": False,
                "keep_alive": "15m",
                "options": {
                    "temperature": 0.2,
                    "num_predict": 140,
                    "num_ctx": 2048,
                },
            }
            if think_supported:
                payload["think"] = False

            t0 = time.perf_counter()
            try:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                reply = str((resp.json().get("message") or {}).get("content") or "").strip()
                dur = round(time.perf_counter() - t0, 4)
                ok, fail_reasons = evaluate_response_assertions(reply, case)
                if not ok and case["cat"] in ("name_recognition", "missing_info", "unsupported_requests"):
                    hallucinations += 1
                if ok:
                    passed += 1
            except Exception as exc:
                dur = round(time.perf_counter() - t0, 4)
                reply = ""
                ok = False
                fail_reasons = [f"Runtime error: {exc}"]
                errors += 1

            rows.append({
                "id": case["id"],
                "cat": case["cat"],
                "passed": ok,
                "failures": fail_reasons,
                "latency_s": dur,
                "word_count": len(reply.split()),
                "reply_preview": reply[:160],
            })

        total_cases = len(cases)
        return {
            "model_id": model_id,
            "total": total_cases,
            "passed": passed,
            "pass_rate": round(passed / total_cases, 4) if total_cases else 0.0,
            "errors": errors,
            "hallucination_guard_failures": hallucinations,
            "hallucination_rate": round(hallucinations / total_cases, 4) if total_cases else 0.0,
            "wall_seconds": round(time.perf_counter() - t_all, 2),
            "rows": rows,
        }
    finally:
        client.close()
