"""Task 5 raw Ollama inference benchmark across prompt classes and context sizes."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from experiments.phase510.model_registry import unload_ollama_model
from experiments.phase510.resource_monitor import (
    capture_resource_snapshot,
    compute_distribution_stats,
)

RAW_BENCHMARK_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "p01_short_greeting",
        "cat": "short_greeting",
        "max_tokens": 48,
        "messages": [
            {"role": "system", "content": "You are Ava, a concise voice assistant."},
            {"role": "user", "content": "Hello Ava, good morning!"},
        ],
    },
    {
        "id": "p02_simple_factual",
        "cat": "simple_factual",
        "max_tokens": 60,
        "messages": [
            {"role": "system", "content": "Answer in one short sentence."},
            {"role": "user", "content": "What is the boiling point of water at sea level?"},
        ],
    },
    {
        "id": "p03_short_support",
        "cat": "customer_support",
        "max_tokens": 90,
        "messages": [
            {"role": "system", "content": "You are Ava, support assistant for Northstar Robotics."},
            {"role": "user", "content": "My Orion R7 joint clicks during startup. What should I check first?"},
        ],
    },
    {
        "id": "p04_multi_sentence",
        "cat": "multi_sentence_explanation",
        "max_tokens": 140,
        "messages": [
            {"role": "system", "content": "Explain concepts clearly in 3-4 sentences."},
            {"role": "user", "content": "Explain why streaming text-to-speech reduces perceived latency in voice AI."},
        ],
    },
    {
        "id": "p05_instruction_follow",
        "cat": "instruction_following",
        "max_tokens": 70,
        "messages": [
            {"role": "system", "content": "Follow output constraints strictly."},
            {"role": "user", "content": "List three primary colors separated strictly by commas, with no extra text."},
        ],
    },
    {
        "id": "p06_structured_json",
        "cat": "structured_json",
        "max_tokens": 90,
        "format_json": True,
        "messages": [
            {"role": "system", "content": "Return valid JSON only matching keys: city, currency, timezone."},
            {"role": "user", "content": "Provide city Bengaluru, currency INR, timezone Asia/Kolkata as JSON."},
        ],
    },
    {
        "id": "p07_short_reasoning",
        "cat": "short_reasoning",
        "max_tokens": 90,
        "messages": [
            {"role": "system", "content": "Solve accurately and briefly."},
            {"role": "user", "content": "A technician installs 4 sensors in 30 minutes. At the same rate, how many minutes for 10 sensors?"},
        ],
    },
    {
        "id": "p08_multi_turn",
        "cat": "multi_turn_conversation",
        "max_tokens": 70,
        "messages": [
            {"role": "system", "content": "You are Ava, a helpful assistant."},
            {"role": "user", "content": "My order ID is NR-1001 and my name is Yash."},
            {"role": "assistant", "content": "Noted Yash, order NR-1001."},
            {"role": "user", "content": "Repeat both my name and order ID."},
        ],
    },
    {
        "id": "p09_long_context",
        "cat": "long_context",
        "max_tokens": 80,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Reference Policy: "
                    + ("Northstar Robotics calibration check paragraph. " * 22)
                    + " Secret audit reference code: NS-AUDIT-774."
                ),
            },
            {"role": "user", "content": "What is the exact secret audit reference code from the system policy?"},
        ],
    },
    {
        "id": "p10_tool_selection",
        "cat": "tool_selection",
        "max_tokens": 120,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_order_status",
                    "description": "Look up live shipping status of an order by order_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Call matching tools immediately when available."},
            {"role": "user", "content": "Check the status of order NR-1001."},
        ],
    },
]


def _run_ollama_stream(
    client: httpx.Client,
    url: str,
    *,
    model_id: str,
    messages: list[dict[str, Any]],
    num_ctx: int,
    num_predict: int,
    temperature: float,
    think_supported: bool,
    format_json: bool = False,
    tools: list[dict[str, Any]] | None = None,
    request_timeout: float = 120.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "stream": not bool(tools),
        "keep_alive": "15m",
        "options": {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": temperature,
        },
    }
    if think_supported:
        payload["think"] = False
    if format_json:
        payload["format"] = "json"
    if tools:
        payload["tools"] = tools

    t0 = time.perf_counter()
    first_tok_s: float | None = None
    text_parts: list[str] = []
    final_meta: dict[str, Any] = {}
    tool_calls_out: list[Any] = []

    if tools:
        resp = client.post(url, json=payload, timeout=request_timeout)
        resp.raise_for_status()
        data = resp.json()
        total_s = time.perf_counter() - t0
        first_tok_s = total_s
        msg = data.get("message") or {}
        text_parts.append(str(msg.get("content") or ""))
        tool_calls_out = list(msg.get("tool_calls") or [])
        final_meta = data
    else:
        with client.stream("POST", url, json=payload, timeout=request_timeout) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                tok = str((chunk.get("message") or {}).get("content") or "")
                if tok:
                    if first_tok_s is None:
                        first_tok_s = time.perf_counter() - t0
                    text_parts.append(tok)
                if chunk.get("done"):
                    final_meta = chunk
                    break
        total_s = time.perf_counter() - t0
        if first_tok_s is None:
            first_tok_s = total_s

    eval_count = int(final_meta.get("eval_count") or 0)
    prompt_eval_count = int(final_meta.get("prompt_eval_count") or 0)
    eval_dur_s = float(final_meta.get("eval_duration") or 0) / 1e9
    prompt_dur_s = float(final_meta.get("prompt_eval_duration") or 0) / 1e9
    load_dur_s = float(final_meta.get("load_duration") or 0) / 1e9
    tps = (eval_count / eval_dur_s) if eval_dur_s > 0 else 0.0

    return {
        "ttft_s": round(first_tok_s, 4),
        "total_s": round(total_s, 4),
        "load_duration_s": round(load_dur_s, 4),
        "prompt_eval_s": round(prompt_dur_s, 4),
        "eval_duration_s": round(eval_dur_s, 4),
        "prompt_tokens": prompt_eval_count,
        "generated_tokens": eval_count,
        "tokens_per_sec": round(tps, 2),
        "response_preview": "".join(text_parts).strip()[:160],
        "tool_calls_count": len(tool_calls_out),
    }


def run_raw_llm_benchmark(
    model_id: str,
    *,
    think_supported: bool,
    base_url: str = "http://127.0.0.1:11434",
    repetitions: int = 3,
    context_sizes: tuple[int, ...] = (1024, 2048, 4096),
) -> dict[str, Any]:
    """Benchmark cold load, warm load, 10 raw prompt classes, and context window sweeps."""
    unload_ollama_model(model_id, base_url=base_url)
    time.sleep(2.0)
    before_snap = capture_resource_snapshot(base_url)

    client = httpx.Client(timeout=240.0, trust_env=False)
    url = f"{base_url.rstrip('/')}/api/chat"
    try:
        # 1. Cold load timing
        cold_res = _run_ollama_stream(
            client,
            url,
            model_id=model_id,
            messages=[{"role": "user", "content": "Hello"}],
            num_ctx=2048,
            num_predict=4,
            temperature=0.0,
            think_supported=think_supported,
            request_timeout=240.0,
        )
        # 2. Warm ping timing
        warm_res = _run_ollama_stream(
            client,
            url,
            model_id=model_id,
            messages=[{"role": "user", "content": "Hello"}],
            num_ctx=2048,
            num_predict=4,
            temperature=0.0,
            think_supported=think_supported,
        )

        # 3. 10 raw prompt classes x repetitions (context=2048)
        rows: list[dict[str, Any]] = []
        errors = 0
        timeouts = 0
        for p in RAW_BENCHMARK_PROMPTS:
            for rep in range(1, repetitions + 1):
                try:
                    m = _run_ollama_stream(
                        client,
                        url,
                        model_id=model_id,
                        messages=p["messages"],
                        num_ctx=2048,
                        num_predict=int(p["max_tokens"]),
                        temperature=0.0 if p.get("tools") or p.get("format_json") else 0.3,
                        think_supported=think_supported,
                        format_json=bool(p.get("format_json")),
                        tools=p.get("tools"),
                    )
                    json_valid = True
                    if p.get("format_json"):
                        try:
                            json.loads(m["response_preview"])
                        except Exception:
                            json_valid = False
                    rows.append({
                        "id": p["id"],
                        "cat": p["cat"],
                        "rep": rep,
                        "json_valid": json_valid,
                        **m,
                    })
                except httpx.TimeoutException:
                    timeouts += 1
                    errors += 1
                except Exception as exc:
                    errors += 1
                    rows.append({"id": p["id"], "cat": p["cat"], "rep": rep, "error": str(exc)})

        loaded_snap = capture_resource_snapshot(base_url)

        # 4. Context size sweep (1024, 2048, 4096) with VRAM monitoring
        ctx_sweep: list[dict[str, Any]] = []
        for ctx_len in context_sizes:
            try:
                cm = _run_ollama_stream(
                    client,
                    url,
                    model_id=model_id,
                    messages=RAW_BENCHMARK_PROMPTS[8]["messages"],
                    num_ctx=ctx_len,
                    num_predict=60,
                    temperature=0.0,
                    think_supported=think_supported,
                )
                snap = capture_resource_snapshot(base_url)
                ps_entry = next((x for x in snap["ollama_ps"] if x.get("name") == model_id), {})
                ctx_sweep.append({
                    "num_ctx": ctx_len,
                    "ok": True,
                    "ttft_s": cm["ttft_s"],
                    "total_s": cm["total_s"],
                    "tokens_per_sec": cm["tokens_per_sec"],
                    "vram_used_mib": snap["gpu"].get("vram_used_mib"),
                    "gpu_offload_pct": ps_entry.get("gpu_offload_pct"),
                })
            except Exception as exc:
                ctx_sweep.append({"num_ctx": ctx_len, "ok": False, "error": str(exc)})

        valid_rows = [r for r in rows if "ttft_s" in r]
        stream_rows = [r for r in valid_rows if r["cat"] != "tool_selection"]
        return {
            "model_id": model_id,
            "cold_load_total_s": cold_res["total_s"],
            "cold_ollama_load_s": cold_res["load_duration_s"],
            "warm_ping_total_s": warm_res["total_s"],
            "repetitions": repetitions,
            "samples_total": len(RAW_BENCHMARK_PROMPTS) * repetitions,
            "errors": errors,
            "timeouts": timeouts,
            "ttft_stats": compute_distribution_stats([r["ttft_s"] for r in stream_rows]),
            "total_latency_stats": compute_distribution_stats([r["total_s"] for r in valid_rows]),
            "tps_stats": compute_distribution_stats([r["tokens_per_sec"] for r in valid_rows]),
            "before_resources": before_snap,
            "during_resources": loaded_snap,
            "context_sweep": ctx_sweep,
            "rows": rows,
        }
    finally:
        client.close()
