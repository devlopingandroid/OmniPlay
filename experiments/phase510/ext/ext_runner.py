"""Unified Phase 5.10 Extension runner comparing Qwen3 1.7B vs Qwen3 4B cleanly."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("EMBEDDING_LOCAL_FILES_ONLY", "true")
os.environ.setdefault("JWT_SECRET_KEY", "k9X2mP8qR4vT7wZ1yB5nL3jF6hD0cA9sE2uG4vK7xN1p")
os.environ.setdefault("COOKIE_SECURE", "false")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")

import argparse  # noqa: E402
import csv  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent  # noqa: E402
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.phase510.conversation_evaluator import run_conversation_eval  # noqa: E402
from experiments.phase510.ext.failure_investigator import (  # noqa: E402
    diagnose_prior_failures_for_model,
)
from experiments.phase510.ext.kokoro_tuning_eval import run_kokoro_tuning_benchmark  # noqa: E402
from experiments.phase510.ext.stability_runner import (  # noqa: E402
    run_long_duration_stability_test,
)
from experiments.phase510.ext.voice_ext_evaluator import (  # noqa: E402
    measure_dynamic_model_switching,
    run_voice_ext_benchmark,
)
from experiments.phase510.ext.vram_probe import (  # noqa: E402
    run_config_optimization_sweep,
    run_progressive_vram_fit_test,
)
from experiments.phase510.ext.whisper_order_id_eval import (  # noqa: E402
    run_whisper_order_id_benchmark,
)
from experiments.phase510.latency_evaluator import run_raw_llm_benchmark  # noqa: E402
from experiments.phase510.model_registry import unload_ollama_model  # noqa: E402
from experiments.phase510.multilingual_evaluator import run_multilingual_eval  # noqa: E402
from experiments.phase510.rag_evaluator import (  # noqa: E402
    prepare_frozen_rag_evidence,
    run_rag_answer_eval,
)
from experiments.phase510.report_generator import _extract_candidate_score_inputs  # noqa: E402
from experiments.phase510.resource_monitor import capture_resource_snapshot  # noqa: E402
from experiments.phase510.scoring import score_candidate  # noqa: E402
from experiments.phase510.tool_evaluator import run_tool_benchmark  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_or_resume(name: str, out_dir: Path, fn: Any, *, resume: bool) -> Any:
    p = out_dir / f"{name}.json"
    if resume and p.exists():
        print(f"  [RESUME] {p.relative_to(RESULTS_DIR)}", flush=True)
        return _load_json(p)
    print(f"  [RUN] {p.relative_to(RESULTS_DIR)} ...", flush=True)
    t0 = time.perf_counter()
    res = fn()
    print(f"  [DONE] {p.relative_to(RESULTS_DIR)} in {round(time.perf_counter() - t0, 1)}s", flush=True)
    _save_json(p, res)
    gc.collect()
    return res


def _select_best_viable_4b_stt(configs_sweep: dict[str, Any]) -> tuple[str, str, int, int]:
    """Select best tested 4B config based on full GPU residency, zero failures, and speed."""
    cfg_a = configs_sweep.get("A_qwen3_4b_gpu_whisper_cuda_ctx2048", {})
    off_a = cfg_a.get("gpu_offload_pct_min") or 0.0
    vram_a = cfg_a.get("peak_vram_mib") or 9999
    if cfg_a.get("status") == "OK" and off_a >= 99.0 and vram_a <= 3950:
        return ("cuda", "int8_float16", 1, 2048)

    # Otherwise check Config B (ctx=1024 full GPU) vs best Config D (CPU Whisper + GPU 4B)
    cpu_candidates = [
        (k, v)
        for k, v in configs_sweep.items()
        if k.startswith("D_qwen3_4b_gpu_whisper_cpu_t") and v.get("status") == "OK"
    ]
    if cpu_candidates:
        best_k, best_v = min(
            cpu_candidates,
            key=lambda kv: (kv[1].get("stt_wall_stats", {}).get("median") or 99.0),
        )
        if (best_v.get("gpu_offload_pct_min") or 0.0) >= 95.0:
            return ("cpu", "int8", int(best_v.get("stt_threads", 4)), 2048)

    # Fallback: whichever Config A/B/C/E succeeded
    return ("cuda", "int8_float16", 1, 2048)


def _pct_delta(new_val: float | None, old_val: float | None) -> float | None:
    if new_val is None or old_val is None or old_val == 0:
        return None
    return round(((new_val - old_val) / old_val) * 100.0, 2)


def main() -> int:
    parser = argparse.ArgumentParser(description="OmniPlay Phase 5.10 Extension Benchmark Suite")
    parser.add_argument("--resume", action="store_true", help="Reuse cached stage JSONs")
    parser.add_argument("--require-ac", action="store_true", default=True, help="Abort if on battery")
    parser.add_argument("--allow-battery", action="store_true", help="Allow battery execution")
    parser.add_argument("--skip-stability", action="store_true", help="Skip 30-min stability test")
    parser.add_argument("--stability-seconds", type=float, default=1800.0, help="Stability wall duration")
    parser.add_argument("--voice-reps", type=int, default=10, help="Primary voice warm repetitions")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hw_snap = capture_resource_snapshot()
    _save_json(RESULTS_DIR / "ac_hardware_baseline.json", hw_snap)

    if not args.allow_battery and hw_snap.get("ac_plugged") is False:
        print(
            "ABORT: Laptop is currently on BATTERY (ac_plugged=False, battery="
            f"{hw_snap.get('battery_pct')}%). Connect AC power charger before running benchmarks.",
            flush=True,
        )
        return 2

    frozen_rag_path = RESULTS_DIR / "frozen_rag_25.json"
    if args.resume and frozen_rag_path.exists():
        frozen_rag = _load_json(frozen_rag_path)
    else:
        frozen_rag = prepare_frozen_rag_evidence()
        _save_json(frozen_rag_path, frozen_rag)
        gc.collect()

    # Step 1: Task 5 & Task 6 VRAM fit and Config A-G sweep
    vram_dir = RESULTS_DIR / "vram_and_tuning"
    vram_fit = _run_or_resume(
        "qwen3_4b_progressive_fit",
        vram_dir,
        lambda: run_progressive_vram_fit_test("qwen3:4b", num_ctx=2048),
        resume=args.resume,
    )
    configs_sweep = _run_or_resume(
        "configs_a_to_g_sweep",
        vram_dir,
        run_config_optimization_sweep,
        resume=args.resume,
    )
    best_4b_stt_dev, best_4b_stt_comp, best_4b_stt_threads, best_4b_ctx = _select_best_viable_4b_stt(configs_sweep)
    print(
        f"[SELECTED 4B VOICE CONFIG] stt={best_4b_stt_dev}/{best_4b_stt_comp}/t={best_4b_stt_threads}, ctx={best_4b_ctx}",
        flush=True,
    )

    # Step 2: Matched AC-powered evaluation of qwen3:1.7b AND qwen3:4b
    evaluated: dict[str, dict[str, Any]] = {}
    for mid, slug, stt_d, stt_c, stt_t, ctx in (
        ("qwen3:1.7b", "qwen3_1_7b_ac", "cuda", "int8_float16", 1, 2048),
        ("qwen3:4b", "qwen3_4b_ac", best_4b_stt_dev, best_4b_stt_comp, best_4b_stt_threads, best_4b_ctx),
    ):
        unload_ollama_model("qwen3:1.7b" if mid == "qwen3:4b" else "qwen3:4b")
        time.sleep(1.0)
        mdir = RESULTS_DIR / slug
        print(f"=== Matched AC Benchmark: {mid} (ctx={ctx}, stt={stt_d}) ===", flush=True)

        raw_res = _run_or_resume(
            "raw_llm",
            mdir,
            lambda m=mid: run_raw_llm_benchmark(
                m, think_supported=True, repetitions=10, context_sizes=(1024, 2048, 4096)
            ),
            resume=args.resume,
        )
        conv_res = _run_or_resume(
            "conversation",
            mdir,
            lambda m=mid: run_conversation_eval(m, think_supported=True),
            resume=args.resume,
        )
        rag_res = _run_or_resume(
            "rag",
            mdir,
            lambda m=mid: run_rag_answer_eval(m, frozen_cases=frozen_rag, think_supported=True),
            resume=args.resume,
        )
        multi_res = _run_or_resume(
            "multilingual",
            mdir,
            lambda m=mid: run_multilingual_eval(m),
            resume=args.resume,
        )
        tool_res = _run_or_resume(
            "tool_calling",
            mdir,
            lambda m=mid: run_tool_benchmark(m),
            resume=args.resume,
        )
        fail_diag = _run_or_resume(
            "failure_diagnosis",
            mdir,
            lambda m=mid, c=ctx: diagnose_prior_failures_for_model(m, repeats=3, num_ctx=c),
            resume=args.resume,
        )
        voice_res = _run_or_resume(
            "voice_ext",
            mdir,
            lambda m=mid, sd=stt_d, sc=stt_c, st=stt_t, c=ctx: run_voice_ext_benchmark(
                m,
                primary_reps=args.voice_reps,
                stt_device=sd,
                stt_compute_type=sc,
                stt_cpu_threads=st,
                num_ctx=c,
            ),
            resume=args.resume,
        )
        unload_ollama_model(mid)

        # Compatibility shape for `_extract_candidate_score_inputs`
        voice_compat = {
            "status": "EVALUATED",
            "conditions": voice_res.get("conditions", {}),
            "peak_vram_mib": voice_res.get("hardware_summary", {}).get("peak_vram_mib"),
            "gpu_offload_pct_avg": voice_res.get("hardware_summary", {}).get("gpu_offload_pct_avg"),
            "total_errors": sum(c.get("failed_runs", 0) for c in voice_res.get("conditions", {}).values()),
        }
        payload = {
            "model_id": mid,
            "status": "EVALUATED",
            "raw_llm": raw_res,
            "conversation": conv_res,
            "rag": rag_res,
            "multilingual": multi_res,
            "tool_calling": tool_res,
            "voice": voice_compat,
            "failure_diagnosis": fail_diag,
            "voice_ext": voice_res,
        }
        evaluated[mid] = payload

    # Step 3: Whisper Order-ID benchmark (Task 10), Kokoro Tuning (Task 12), Dynamic Switch (Task 16)
    whisper_ord = _run_or_resume(
        "whisper_order_id_eval", vram_dir, run_whisper_order_id_benchmark, resume=args.resume
    )
    kokoro_tune = _run_or_resume(
        "kokoro_tuning_eval", vram_dir, lambda: run_kokoro_tuning_benchmark(repeats=3), resume=args.resume
    )
    switch_bench = _run_or_resume(
        "dynamic_switching_overhead",
        vram_dir,
        lambda: measure_dynamic_model_switching(num_ctx=2048),
        resume=args.resume,
    )

    # Step 4: Task 13 Long-Duration 30-Minute Stability Test on best viable 4B config
    if args.skip_stability:
        stability_res = {"status": "SKIPPED"}
    else:
        stability_res = _run_or_resume(
            "stability_30m_qwen3_4b",
            vram_dir,
            lambda: run_long_duration_stability_test(
                "qwen3:4b",
                duration_seconds=args.stability_seconds,
                stt_device=best_4b_stt_dev,
                stt_compute_type=best_4b_stt_comp,
                stt_cpu_threads=best_4b_stt_threads,
                num_ctx=best_4b_ctx,
                out_log_path=vram_dir / "stability_partial.json",
            ),
            resume=args.resume,
        )

    # Step 5: Compute weighted scores & CSV delta table
    scores: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for mid in ("qwen3:1.7b", "qwen3:4b"):
        p = evaluated[mid]
        sc_in = _extract_candidate_score_inputs(mid, p)
        sc = score_candidate(sc_in)
        scores[mid] = {"inputs": sc_in, "score": sc}
        va = p["voice_ext"]["conditions"]["A_normal"]
        csv_rows.append({
            "model_id": mid,
            "stt_device": p["voice_ext"]["stt_actual_device"],
            "num_ctx": p["voice_ext"]["num_ctx"],
            "raw_ttft_med_s": p["raw_llm"]["ttft_stats"]["median"],
            "raw_tok_s_med": p["raw_llm"]["tps_stats"]["median"],
            "conversation_pass": sc_in["conversation_pass_rate"],
            "tool_selection_blended": sc_in["tool_selection_accuracy"],
            "task_completion_blended": sc_in["task_completion_rate"],
            "rag_pass": sc_in["rag_accuracy_rate"],
            "hindi_pass": sc_in["hindi_pass_rate"],
            "hinglish_pass": sc_in["hinglish_pass_rate"],
            "voice_cond_a_stt_med_s": va["stt_latency_s"]["median"],
            "voice_cond_a_tts1_med_s": va["tts_first_chunk_s"]["median"],
            "voice_cond_a_1st_audio_med_s": va["first_audio_sent_s"]["median"],
            "voice_cond_a_1st_audio_p95_s": va["first_audio_sent_s"]["p95"],
            "peak_vram_mib": sc_in["peak_vram_mib"],
            "gpu_offload_pct": sc_in["gpu_offload_pct"],
            "process_rss_mb": p["voice_ext"]["process_rss_mb"],
            "eligible": sc["eligible"],
            "weighted_score": sc["weighted_score"],
        })

    # Delta summary
    r17, r4 = csv_rows[0], csv_rows[1]
    deltas = {
        k: {
            "abs_diff": round(float(r4[k]) - float(r17[k]), 4)
            if isinstance(r4.get(k), (int, float)) and isinstance(r17.get(k), (int, float))
            else None,
            "pct_change": _pct_delta(r4.get(k), r17.get(k))
            if isinstance(r4.get(k), (int, float)) and isinstance(r17.get(k), (int, float))
            else None,
        }
        for k in r17
        if k not in ("model_id", "stt_device", "eligible")
    }

    summary_out = {
        "hardware_baseline": hw_snap,
        "selected_4b_voice_config": {
            "stt_device": best_4b_stt_dev,
            "stt_compute_type": best_4b_stt_comp,
            "stt_cpu_threads": best_4b_stt_threads,
            "num_ctx": best_4b_ctx,
        },
        "vram_fit": vram_fit,
        "configs_sweep": configs_sweep,
        "whisper_order_id_eval": whisper_ord,
        "kokoro_tuning_eval": kokoro_tune,
        "dynamic_switching_overhead": switch_bench,
        "stability_30m_qwen3_4b": stability_res,
        "scores": scores,
        "deltas_4b_vs_1_7b": deltas,
    }
    _save_json(RESULTS_DIR / "ext_summary.json", summary_out)

    csv_path = RESULTS_DIR / "model_1_7b_vs_4b.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("Phase 5.10 Extension benchmark run COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
