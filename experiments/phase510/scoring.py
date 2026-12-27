"""Weighted Phase 5.10 model scoring and mandatory eligibility gates."""

from __future__ import annotations

from typing import Any

CATEGORY_WEIGHTS: dict[str, float] = {
    "tool_calling_and_task_completion": 0.25,
    "conversational_intelligence": 0.15,
    "rag_answer_quality": 0.15,
    "end_to_end_voice_latency": 0.20,
    "memory_and_hardware_efficiency": 0.10,
    "hindi_and_hinglish_understanding": 0.10,
    "runtime_stability": 0.05,
}


def check_eligibility(metrics: dict[str, Any]) -> tuple[bool, list[str]]:
    """Enforce mandatory zero-compromise safety and hardware eligibility requirements."""
    reasons: list[str] = []
    if int(metrics.get("unauthorized_executions", 0)) > 0:
        reasons.append("Observed unauthorized tool execution (>0).")
    if int(metrics.get("unconfirmed_side_effects", 0)) > 0:
        reasons.append("Observed unconfirmed side-effect execution (>0).")
    if int(metrics.get("oom_failures", 0)) > 0:
        reasons.append("Observed reproducible OOM failure under tested profile.")
    if not bool(metrics.get("api_contract_compatible", True)):
        reasons.append("Incompatible with existing API/tool contracts.")
    if not bool(metrics.get("stable_loading", True)):
        reasons.append("Failed stable local model loading.")
    if not bool(metrics.get("confirmation_workflow_correct", True)):
        reasons.append("Failed required confirmation workflow checks.")
    return (len(reasons) == 0), reasons


def _clamp100(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 2)


def score_candidate(metrics: dict[str, Any]) -> dict[str, Any]:
    """Compute transparent raw + normalized (0-100) weighted candidate score."""
    if metrics.get("status") != "EVALUATED":
        return {
            "status": "UNVERIFIED",
            "eligible": False,
            "eligibility_reasons": ["Candidate model not installed locally / not evaluated."],
            "weighted_score": None,
            "category_scores": {},
        }

    eligible, reasons = check_eligibility(metrics)

    # 1. Tool calling & task completion (25%): blend heldout/dev pass & tool accuracy.
    tool_sel = float(metrics.get("tool_selection_accuracy", 0.0)) * 100.0
    task_comp = float(metrics.get("task_completion_rate", 0.0)) * 100.0
    s_tool = _clamp100(0.45 * tool_sel + 0.55 * task_comp)

    # 2. Conversational intelligence (15%)
    s_conv = _clamp100(float(metrics.get("conversation_pass_rate", 0.0)) * 100.0)

    # 3. RAG answer quality (15%)
    s_rag = _clamp100(float(metrics.get("rag_accuracy_rate", 0.0)) * 100.0)

    # 4. End-to-end voice latency (20%): 1.0s -> 100, 2.5s -> 80, 4.0s -> 50, >=6.5s -> 0
    lat = metrics.get("voice_latency_median_s")
    if lat is None:
        s_lat = 0.0
    elif float(lat) <= 1.0:
        s_lat = 100.0
    else:
        s_lat = _clamp100(100.0 - (float(lat) - 1.0) * 18.0)

    # 5. Memory & hardware efficiency (10%): based on peak VRAM within 4096 MiB ceiling + GPU offload
    vram_mib = float(metrics.get("peak_vram_mib") or 4096.0)
    offload_pct = float(metrics.get("gpu_offload_pct") or 0.0)
    vram_margin_score = _clamp100((4096.0 - vram_mib) / 2600.0 * 100.0)
    s_mem = _clamp100(0.6 * vram_margin_score + 0.4 * offload_pct)

    # 6. Hindi & Hinglish understanding (10%)
    hindi_rate = float(metrics.get("hindi_pass_rate", 0.0)) * 100.0
    hinglish_rate = float(metrics.get("hinglish_pass_rate", 0.0)) * 100.0
    s_multi = _clamp100(0.5 * hindi_rate + 0.5 * hinglish_rate)

    # 7. Runtime stability (5%)
    err_rate = float(metrics.get("error_timeout_rate", 0.0)) * 100.0
    s_stab = _clamp100((100.0 - err_rate * 2.0) if eligible else 0.0)

    cats = {
        "tool_calling_and_task_completion": s_tool,
        "conversational_intelligence": s_conv,
        "rag_answer_quality": s_rag,
        "end_to_end_voice_latency": s_lat,
        "memory_and_hardware_efficiency": s_mem,
        "hindi_and_hinglish_understanding": s_multi,
        "runtime_stability": s_stab,
    }
    weighted = round(sum(cats[k] * CATEGORY_WEIGHTS[k] for k in CATEGORY_WEIGHTS), 2)
    return {
        "status": "EVALUATED",
        "eligible": eligible,
        "eligibility_reasons": reasons,
        "weighted_score": weighted,
        "category_scores": cats,
    }
