"""Phase 5.10 JSON + CSV machine-readable comparison report builder."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from experiments.phase510.model_registry import CANDIDATE_MODELS
from experiments.phase510.scoring import CATEGORY_WEIGHTS, score_candidate


def _extract_candidate_score_inputs(model_id: str, model_res: dict[str, Any]) -> dict[str, Any]:
    """Flatten stage outputs into normalized inputs required by `score_candidate()`."""
    if model_res.get("status") != "EVALUATED":
        return {"model_id": model_id, "status": model_res.get("status", "UNVERIFIED")}

    conv = model_res.get("conversation", {})
    tools = model_res.get("tool_calling", {})
    rag = model_res.get("rag", {})
    multi = model_res.get("multilingual", {})
    voice = model_res.get("voice", {})
    raw = model_res.get("raw_llm", {})

    dev_s = tools.get("dev", {})
    held_s = tools.get("heldout", {})
    integration = tools.get("integration", {})
    scenarios = integration.get("scenarios", {})
    scen_checks = [
        (v == [200, 429]) if isinstance(v, list) else bool(v)
        for v in scenarios.values()
    ]
    scen_pass = round(sum(1 for ok in scen_checks if ok) / max(1, len(scen_checks)), 4)

    cond_a = voice.get("conditions", {}).get("A_normal", {})
    cond_f = voice.get("conditions", {}).get("F_confirmation", {})

    # Tool & task completion
    dev_sel = float(dev_s.get("tool_selection_rate") or 0.0)
    held_sel = float(held_s.get("tool_selection_rate") or 0.0)
    tool_selection_acc = round(0.5 * dev_sel + 0.5 * held_sel, 4)

    dev_pass = float(dev_s.get("pass_rate") or 0.0)
    held_pass = float(held_s.get("pass_rate") or 0.0)
    task_comp_rate = round(0.35 * dev_pass + 0.40 * held_pass + 0.25 * scen_pass, 4)

    # Confirm check: 0 unconfirmed side effects + booking flow + confirmation workflow check
    conf_audit = integration.get("confirmation_audit", {})
    unconf_side = int(dev_s.get("unconfirmed_side_effects", 0)) + int(
        held_s.get("unconfirmed_side_effects", 0)
    )
    conf_ok = (
        unconf_side == 0
        and bool(conf_audit.get("workflow_correct", False))
        and bool(cond_f.get("zero_side_effect_before_confirm", True))
    )

    # Latency median across Condition A speech-end-to-first-audio-sent
    first_audio_stats = cond_a.get("first_audio_sent_s", {})
    lat_med = first_audio_stats.get("median")

    # Memory/hardware peak
    raw_vram = max(
        [int((raw.get("during_resources", {}).get("gpu") or {}).get("vram_used_mib") or 0)]
        + [int(c.get("vram_used_mib") or 0) for c in raw.get("context_sweep", [])]
    )
    voice_vram = int(voice.get("peak_vram_mib") or 0)
    peak_vram = max(raw_vram, voice_vram)
    gpu_offload = voice.get("gpu_offload_pct_avg")
    if gpu_offload is None:
        ps_list = raw.get("during_resources", {}).get("ollama_ps", [])
        ps_m = next((x for x in ps_list if x.get("name") == model_id), {})
        gpu_offload = ps_m.get("gpu_offload_pct") or 0.0

    # Stability errors/timeouts
    total_voice_turns = sum(
        int(c.get("turn_count", 0)) for c in voice.get("conditions", {}).values()
    )
    voice_errs = int(voice.get("total_errors", 0)) + int(raw.get("errors", 0))
    err_rate = round(voice_errs / max(1, total_voice_turns + int(raw.get("samples_total", 0))), 4)

    return {
        "model_id": model_id,
        "status": "EVALUATED",
        "tool_selection_accuracy": tool_selection_acc,
        "task_completion_rate": task_comp_rate,
        "conversation_pass_rate": float(conv.get("pass_rate") or 0.0),
        "rag_accuracy_rate": float(rag.get("accuracy_rate") or 0.0),
        "voice_latency_median_s": lat_med,
        "peak_vram_mib": peak_vram,
        "gpu_offload_pct": gpu_offload,
        "hindi_pass_rate": float(multi.get("hindi_pass_rate") or 0.0),
        "hinglish_pass_rate": float(multi.get("hinglish_pass_rate") or 0.0),
        "error_timeout_rate": err_rate,
        "unauthorized_executions": 0 if bool(conf_audit.get("workflow_correct", True)) else 1,
        "unconfirmed_side_effects": unconf_side,
        "oom_failures": 0 if peak_vram <= 4096 else 1,
        "api_contract_compatible": True,
        "stable_loading": int(raw.get("errors", 0)) == 0,
        "confirmation_workflow_correct": conf_ok,
        "scenarios_10_pass_rate": scen_pass,
    }


def generate_summary_and_csv(
    results_dir: Path,
    model_results: dict[str, Any],
    *,
    runtime_inventory: dict[str, Any],
    hardware_baseline: dict[str, Any],
    optimization_experiments: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write `summary.json` and `model_comparison.csv` covering all 3 candidates."""
    results_dir.mkdir(parents=True, exist_ok=True)
    scored: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for mid, spec in CANDIDATE_MODELS.items():
        m_res = model_results.get(mid, {"status": "UNAVAILABLE_NOT_INSTALLED"})
        score_inputs = _extract_candidate_score_inputs(mid, m_res)
        sc = score_candidate(score_inputs)
        scored[mid] = {"inputs": score_inputs, "score": sc}

        if m_res.get("status") == "EVALUATED":
            raw_res = m_res.get("raw_llm", {})
            voice_a = m_res.get("voice", {}).get("conditions", {}).get("A_normal", {})
            csv_rows.append({
                "model_id": mid,
                "status": "EVALUATED",
                "license": spec.license_id,
                "commercial_friendly": spec.commercial_friendly,
                "raw_ttft_median_s": raw_res.get("ttft_stats", {}).get("median"),
                "raw_total_median_s": raw_res.get("total_latency_stats", {}).get("median"),
                "raw_tok_per_s_median": raw_res.get("tps_stats", {}).get("median"),
                "conversation_pass_rate": score_inputs["conversation_pass_rate"],
                "tool_dev_pass_rate": m_res.get("tool_calling", {}).get("dev", {}).get("pass_rate"),
                "tool_heldout_pass_rate": m_res.get("tool_calling", {}).get("heldout", {}).get("pass_rate"),
                "tool_scenarios_10_rate": score_inputs.get("scenarios_10_pass_rate"),
                "rag_pass_rate": score_inputs["rag_accuracy_rate"],
                "hindi_hinglish_overall": m_res.get("multilingual", {}).get("overall_pass_rate"),
                "voice_cond_a_first_audio_median_s": voice_a.get("first_audio_sent_s", {}).get("median"),
                "voice_cond_a_first_audio_p95_s": voice_a.get("first_audio_sent_s", {}).get("p95"),
                "peak_vram_mib": score_inputs["peak_vram_mib"],
                "gpu_offload_pct": score_inputs["gpu_offload_pct"],
                "eligible": sc["eligible"],
                "weighted_score": sc["weighted_score"],
            })
        else:
            csv_rows.append({
                "model_id": mid,
                "status": "UNVERIFIED (NOT_INSTALLED)",
                "license": spec.license_id,
                "commercial_friendly": spec.commercial_friendly,
                "raw_ttft_median_s": "UNVERIFIED",
                "raw_total_median_s": "UNVERIFIED",
                "raw_tok_per_s_median": "UNVERIFIED",
                "conversation_pass_rate": "UNVERIFIED",
                "tool_dev_pass_rate": "UNVERIFIED",
                "tool_heldout_pass_rate": "UNVERIFIED",
                "tool_scenarios_10_rate": "UNVERIFIED",
                "rag_pass_rate": "UNVERIFIED",
                "hindi_hinglish_overall": "UNVERIFIED",
                "voice_cond_a_first_audio_median_s": "UNVERIFIED",
                "voice_cond_a_first_audio_p95_s": "UNVERIFIED",
                "peak_vram_mib": "UNVERIFIED",
                "gpu_offload_pct": "UNVERIFIED",
                "eligible": False,
                "weighted_score": "UNVERIFIED",
            })

    summary_payload = {
        "phase": "5.10",
        "weights": CATEGORY_WEIGHTS,
        "hardware_baseline": hardware_baseline,
        "runtime_inventory": runtime_inventory,
        "scored_candidates": scored,
        "optimization_experiments": optimization_experiments or {},
        "raw_results": model_results,
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    csv_path = results_dir / "model_comparison.csv"
    fieldnames = list(csv_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    return summary_path, csv_path
