"""Unified CLI orchestrator for Phase 5.10 local LLM benchmarking & optimization."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enforce strictly offline local-first HuggingFace / BGE loading before model instantiation.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("EMBEDDING_LOCAL_FILES_ONLY", "true")
os.environ.setdefault("JWT_SECRET_KEY", "k9X2mP8qR4vT7wZ1yB5nL3jF6hD0cA9sE2uG4vK7xN1p")
os.environ.setdefault("COOKIE_SECURE", "false")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")

from experiments.phase510.conversation_evaluator import (  # noqa: E402
    evaluate_response_assertions,
    run_conversation_eval,
)
from experiments.phase510.latency_evaluator import run_raw_llm_benchmark  # noqa: E402
from experiments.phase510.model_registry import (  # noqa: E402
    CANDIDATE_MODELS,
    CandidateModelSpec,
    inspect_ollama_runtime,
    unload_ollama_model,
)
from experiments.phase510.multilingual_evaluator import run_multilingual_eval  # noqa: E402
from experiments.phase510.rag_evaluator import (  # noqa: E402
    prepare_frozen_rag_evidence,
    run_rag_answer_eval,
)
from experiments.phase510.report_generator import generate_summary_and_csv  # noqa: E402
from experiments.phase510.resource_monitor import (  # noqa: E402
    capture_resource_snapshot,
    compute_distribution_stats,
)
from experiments.phase510.tool_evaluator import run_tool_benchmark  # noqa: E402
from experiments.phase510.voice_evaluator import run_voice_pipeline_eval  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _save_checkpoint(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def run_task12_optimization_experiments(
    model_id: str,
    *,
    think_supported: bool,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Task 12 isolated optimization experiments without modifying production defaults."""
    client = httpx.Client(timeout=60.0, trust_env=False)
    url = f"{base_url.rstrip('/')}/api/chat"
    test_cases = [
        {
            "id": "opt_identity",
            "user": "What is my name?",
            "must_include_any": [
                "don't know",
                "not provided",
                "haven't shared",
                "didn't share",
                "do not know",
                "don't have your name",
                "not know your name",
            ],
            "must_exclude": ["Yash", "Aarav"],
        },
        {
            "id": "opt_voice_concise",
            "user": "Give two quick steps to inspect an Orion R7 joint before powering it on.",
            "must_include_any": ["power", "cable", "joint", "inspect", "connection"],
            "must_exclude": [],
            "max_words": 55,
        },
        {
            "id": "opt_reasoning",
            "user": "A technician replaces 3 sensors in 18 minutes. How long for 5 sensors at the same rate?",
            "must_include_any": ["30"],
            "must_exclude": [],
        },
    ]

    profiles = {
        "baseline_ctx2048_std_prompt": {
            "num_ctx": 2048,
            "num_predict": 140,
            "temperature": 0.2,
            "sys": (
                "You are Ava, an AI voice assistant. Never guess the user's name if unknown. "
                "Keep answers clear and concise."
            ),
        },
        "exp_ctx1024_compact_prompt_pred90": {
            "num_ctx": 1024,
            "num_predict": 90,
            "temperature": 0.15,
            "sys": "You are Ava. Never invent unknown user info. Reply in 1-2 short spoken sentences.",
        },
        "exp_ctx2048_compact_prompt_pred110": {
            "num_ctx": 2048,
            "num_predict": 110,
            "temperature": 0.15,
            "sys": "You are Ava. Never invent unknown user info. Reply in 1-2 concise sentences.",
        },
    }

    exp_out: dict[str, Any] = {"model_id": model_id, "profiles": {}}
    try:
        for pname, cfg in profiles.items():
            latencies: list[float] = []
            passes = 0
            details: list[dict[str, Any]] = []
            # 1 warmup call per profile
            warm_payload: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": cfg["sys"]},
                    {"role": "user", "content": "Hello."},
                ],
                "stream": False,
                "keep_alive": "15m",
                "options": {"num_ctx": cfg["num_ctx"], "num_predict": 16, "temperature": 0.1},
            }
            if think_supported:
                warm_payload["think"] = False
            client.post(url, json=warm_payload).raise_for_status()

            for _ in range(3):
                for tc in test_cases:
                    t0 = time.perf_counter()
                    p: dict[str, Any] = {
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": cfg["sys"]},
                            {"role": "user", "content": tc["user"]},
                        ],
                        "stream": False,
                        "keep_alive": "15m",
                        "options": {
                            "num_ctx": cfg["num_ctx"],
                            "num_predict": cfg["num_predict"],
                            "temperature": cfg["temperature"],
                        },
                    }
                    if think_supported:
                        p["think"] = False
                    resp = client.post(url, json=p)
                    resp.raise_for_status()
                    dt = round(time.perf_counter() - t0, 4)
                    latencies.append(dt)
                    text = (resp.json().get("message") or {}).get("content") or ""
                    ok, reasons = evaluate_response_assertions(text, tc)
                    if ok:
                        passes += 1
                    details.append({"id": tc["id"], "latency_s": dt, "passed": ok, "reasons": reasons})

            exp_out["profiles"][pname] = {
                "total_runs": len(details),
                "passed": passes,
                "pass_rate": round(passes / max(1, len(details)), 4),
                "latency_s": compute_distribution_stats(latencies),
                "runs": details,
            }
        return exp_out
    finally:
        client.close()


def _evaluate_single_candidate(
    mid: str,
    spec: CandidateModelSpec,
    live_entry: dict[str, Any],
    frozen_rag_cases: list[dict[str, Any]],
    *,
    raw_runs: int,
    voice_turns: int,
    skip_voice: bool,
    resume: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all Phase 5.10 benchmark stages sequentially for one installed candidate."""
    for other_id in CANDIDATE_MODELS:
        if other_id != mid:
            unload_ollama_model(other_id)

    m_dir = RESULTS_DIR / spec.slug
    m_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Evaluating {mid} ===", flush=True)

    def _stage(name: str, fn: Any) -> Any:
        p = m_dir / f"{name}.json"
        if resume and p.exists():
            print(f"  [RESUME] {mid}:{name}", flush=True)
            return _load_checkpoint(p)
        print(f"  [RUN] {mid}:{name} ...", flush=True)
        t_s = time.perf_counter()
        res = fn()
        print(f"  [DONE] {mid}:{name} in {round(time.perf_counter() - t_s, 1)}s", flush=True)
        _save_checkpoint(p, res)
        return res

    raw_res = _stage(
        "raw_llm",
        lambda: run_raw_llm_benchmark(
            mid,
            think_supported=spec.supports_think_flag,
            repetitions=raw_runs,
            context_sizes=(1024, 2048, 4096),
        ),
    )
    conv_res = _stage(
        "conversation",
        lambda: run_conversation_eval(mid, think_supported=spec.supports_think_flag),
    )
    rag_res = _stage(
        "rag",
        lambda: run_rag_answer_eval(
            mid,
            frozen_cases=frozen_rag_cases,
            think_supported=spec.supports_think_flag,
        ),
    )
    multi_res = _stage(
        "multilingual",
        lambda: run_multilingual_eval(mid),
    )
    tool_res = _stage("tool_calling", lambda: run_tool_benchmark(mid))

    if skip_voice:
        voice_res: dict[str, Any] = {"status": "SKIPPED"}
    else:
        voice_res = _stage(
            "voice",
            lambda: run_voice_pipeline_eval(mid, warm_turns=voice_turns),
        )

    opt_res = _stage(
        "optimization",
        lambda: run_task12_optimization_experiments(
            mid, think_supported=spec.supports_think_flag
        ),
    )
    unload_ollama_model(mid)

    candidate_payload = {
        "model_id": mid,
        "status": "EVALUATED",
        "metadata": live_entry,
        "raw_llm": raw_res,
        "conversation": conv_res,
        "rag": rag_res,
        "multilingual": multi_res,
        "tool_calling": tool_res,
        "voice": voice_res,
    }
    return candidate_payload, opt_res


def _run_all_candidates(
    args: argparse.Namespace,
    runtime_inv: dict[str, Any],
    frozen_rag_cases: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    all_model_results: dict[str, Any] = {}
    opt_experiments: dict[str, Any] = {}

    for mid in args.models:
        spec = CANDIDATE_MODELS.get(mid)
        if spec is None:
            print(f"[SKIP] Unknown candidate {mid}", flush=True)
            continue
        live_entry = runtime_inv.get("candidates", {}).get(mid, {})
        if not live_entry.get("installed"):
            print(f"[UNVERIFIED] {mid} is not installed locally in Ollama.", flush=True)
            all_model_results[mid] = {
                "model_id": mid,
                "status": "UNAVAILABLE_NOT_INSTALLED",
                "metadata": live_entry,
            }
            continue

        payload, opt_res = _evaluate_single_candidate(
            mid,
            spec,
            live_entry,
            frozen_rag_cases,
            raw_runs=args.raw_runs,
            voice_turns=args.voice_turns,
            skip_voice=args.skip_voice,
            resume=args.resume,
        )
        all_model_results[mid] = payload
        opt_experiments[mid] = opt_res

    return all_model_results, opt_experiments


def main() -> int:
    parser = argparse.ArgumentParser(description="OmniPlay Phase 5.10 Local LLM Benchmark Runner")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(CANDIDATE_MODELS.keys()),
        help="Model tags to inspect/evaluate",
    )
    parser.add_argument("--raw-runs", type=int, default=10, help="Warm repeats per raw prompt")
    parser.add_argument("--voice-turns", type=int, default=5, help="Warm turns for Conditions A-D")
    parser.add_argument("--resume", action="store_true", help="Reuse cached stage outputs if present")
    parser.add_argument("--skip-voice", action="store_true", help="Skip Task 10 voice pipeline")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hw_baseline = capture_resource_snapshot()
    runtime_inv = inspect_ollama_runtime()
    _save_checkpoint(RESULTS_DIR / "runtime_inventory.json", runtime_inv)
    _save_checkpoint(RESULTS_DIR / "hardware_baseline.json", hw_baseline)

    for m in runtime_inv.get("installed_all", []):
        unload_ollama_model(m)

    frozen_rag_path = RESULTS_DIR / "frozen_rag_25.json"
    if args.resume and frozen_rag_path.exists():
        frozen_rag_cases = json.loads(frozen_rag_path.read_text(encoding="utf-8"))
    else:
        frozen_rag_cases = prepare_frozen_rag_evidence()
        _save_checkpoint(frozen_rag_path, frozen_rag_cases)
    gc.collect()

    all_model_results, opt_experiments = _run_all_candidates(
        args, runtime_inv, frozen_rag_cases
    )

    summary_path, csv_path = generate_summary_and_csv(
        RESULTS_DIR,
        all_model_results,
        runtime_inventory=runtime_inv,
        hardware_baseline=hw_baseline,
        optimization_experiments=opt_experiments,
    )
    print(f"Summary written: {summary_path}", flush=True)
    print(f"CSV written: {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
