"""Task 9 & 16: Real-world 10-rep voice benchmark (Conditions A-I) & switching overhead."""

from __future__ import annotations

import math
import os
from pathlib import Path
import statistics
import tempfile
import time
from typing import Any
from uuid import UUID

import httpx
import psutil
import soundfile as sf

from backend.models.agent import Agent
from backend.models.base import utc_now
from backend.models.message import Message
from experiments.phase58_benchmark import _build_isolated_rag_tool_env
from experiments.phase59_benchmark import _start_northstar_mock, _stop_proc
from experiments.phase510.ext.vram_probe import ResourceSampler
from experiments.phase510.model_registry import unload_ollama_model
from experiments.phase510.voice_evaluator import _get_or_create_pcm, _stream_ws_turn
from tests.conftest import get_ws_ticket


def _extended_stats(values: list[float]) -> dict[str, float | int | None]:
    """Compute min, max, mean, median, p90, p95, p99, and stdev strictly."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {
            "n": 0, "min": None, "max": None, "mean": None,
            "median": None, "p90": None, "p95": None, "p99": None, "stdev": None,
        }
    s = sorted(clean)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
        return round(s[idx], 4)

    return {
        "n": n,
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "mean": round(statistics.mean(s), 4),
        "median": round(statistics.median(s), 4),
        "p90": _pct(0.90),
        "p95": _pct(0.95),
        "p99": _pct(0.99),
        "stdev": round(statistics.stdev(s), 4) if n >= 2 else 0.0,
    }


def _summarize_ext_turns(turns: list[dict[str, Any]]) -> dict[str, Any]:
    def _vals(key: str) -> list[float]:
        return [
            float(t["metrics"][key])
            for t in turns
            if isinstance(t["metrics"].get(key), (int, float))
        ]

    ok_turns = [t for t in turns if not t["errors"] and not t["timed_out"]]
    return {
        "turn_count": len(turns),
        "successful_runs": len(ok_turns),
        "failed_runs": len(turns) - len(ok_turns),
        "negative_metric_count": sum(len(t["negative_metrics"]) for t in turns),
        "vad_delay_ms": _extended_stats(_vals("endpoint_detection_delay_ms")),
        "stt_latency_s": _extended_stats(_vals("stt_latency_seconds")),
        "stt_infer_s": _extended_stats(_vals("stt_infer_seconds")),
        "rag_retrieval_s": _extended_stats(_vals("total_retrieval_latency_seconds")),
        "tool_orch_s": _extended_stats(_vals("agent_orchestration_latency_seconds")),
        "tool_exec_s": _extended_stats(_vals("tool_execution_latency_seconds")),
        "llm_ttft_s": _extended_stats(_vals("llm_ttft_seconds")),
        "llm_total_s": _extended_stats(_vals("llm_total_latency_seconds")),
        "sentence_buffer_s": _extended_stats(_vals("sentence_buffer_delay_seconds")),
        "tts_first_chunk_s": _extended_stats(_vals("tts_first_chunk_seconds")),
        "tts_total_s": _extended_stats(_vals("tts_total_latency_seconds")),
        "first_audio_sent_s": _extended_stats(_vals("time_to_first_audio_sent_seconds")),
        "server_turn_total_s": _extended_stats(_vals("turn_total_seconds")),
        "turns": turns,
    }


def run_voice_ext_benchmark(
    model_id: str,
    *,
    primary_reps: int = 10,
    stt_device: str = "auto",
    stt_compute_type: str = "int8",
    stt_cpu_threads: int = 4,
    num_ctx: int = 2048,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Run Task 9 real voice WebSocket Conditions A-G & I with continuous HW monitoring."""
    for m in ("qwen3:1.7b", "qwen3:4b"):
        if m != model_id:
            unload_ollama_model(m, base_url)
    time.sleep(1.0)

    proc, mock_url, port = _start_northstar_mock()
    try:
        with tempfile.TemporaryDirectory(prefix="p510ext_voice_", ignore_cleanup_errors=True) as td:
            env = _build_isolated_rag_tool_env(
                Path(td), northstar_url=mock_url, use_real_vad_stt_tts=False
            )
            s = env["settings"]
            s.LLM_MODEL = model_id
            s.LLM_CONTEXT_SIZE = num_ctx
            s.STT_DEVICE = stt_device
            s.STT_COMPUTE_TYPE = stt_compute_type
            s.STT_CPU_THREADS = stt_cpu_threads
            s.HTTP_TOOLS_ALLOWED_PORTS = [port]
            s.HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS = ["127.0.0.1", f"127.0.0.1:{port}"]
            s.JWT_ACCESS_TOKEN_EXPIRE_MINUTES = 180
            try:
                client = env["client"]
                login_resp = client.post(
                    "/api/v1/auth/login",
                    json={"email": "bench@example.com", "password": "Password123!"},
                )
                assert login_resp.status_code == 200, login_resp.text
                fresh_tok = login_resp.json()["access_token"]
                ah = {"Authorization": f"Bearer {fresh_tok}"}
                client.headers.update(ah)
                sf_factory = env["sf"]
                manager = env["manager"]

                with sf_factory() as db:
                    for aid in (UUID(env["agent_id"]), UUID(env["voice_agent_id"])):
                        ag = db.get(Agent, aid)
                        if ag is not None:
                            ag.llm_model = model_id
                    db.commit()

                rag_agent = client.post(
                    "/api/v1/agents",
                    headers=ah,
                    json={
                        "name": "ExtRAGVoice",
                        "system_prompt": "You are Ava, Northstar Robotics assistant. Answer concisely.",
                        "llm_model": model_id,
                        "rag_enabled": True,
                        "knowledge_response_policy": "hybrid",
                        "tools_enabled": False,
                        "max_tokens": 140,
                        "temperature": 0.2,
                    },
                ).json()
                client.post(
                    f"/api/v1/agents/{rag_agent['id']}/knowledge-bases",
                    headers=ah,
                    json={"knowledge_base_id": env["kb_id"]},
                )

                tools_agent = client.post(
                    "/api/v1/agents",
                    headers=ah,
                    json={
                        "name": "ExtToolsVoice",
                        "system_prompt": "You are Ava, Northstar assistant. Use tools concisely and never fabricate.",
                        "llm_model": model_id,
                        "rag_enabled": False,
                        "tools_enabled": True,
                        "tool_execution_policy": "confirm_side_effects",
                        "max_tool_calls_per_turn": 4,
                        "max_tokens": 140,
                        "temperature": 0.2,
                    },
                ).json()
                for tid in env["tool_ids"].values():
                    client.post(f"/api/v1/agents/{tools_agent['id']}/tools", headers=ah, json={"tool_id": tid})

                manager.get_vad()
                stt_p = manager.get_stt()
                manager.get_tts()
                manager.get_llm()
                manager.warmup_all()
                tts_p = manager.get_tts()

                # Cached identical PCM payloads (reusing Phase 5.10 WAVs for strict A/B fairness)
                pcm_a = _get_or_create_pcm("cond_a_normal", "Hello Ava, can you tell me how fast sound travels in air?", tts_p)
                pcm_b = _get_or_create_pcm("cond_b_rag", "What is the price and standard warranty of the Orion R7 Robotics Kit?", tts_p)
                pcm_c = _get_or_create_pcm("cond_c_tools", "Check the live shipping status of order NR-1001 please.", tts_p)
                pcm_d = _get_or_create_pcm("cond_d_combo", "What is the Orion R7 price in policy and check order NR-1001 status?", tts_p)
                pcm_e1 = _get_or_create_pcm("cond_e1_intro", "My name is Yash Goel and I am calling from Bengaluru.", tts_p)
                pcm_e2 = _get_or_create_pcm("cond_e2_order", "Check order NR-1001 status right now.", tts_p)
                pcm_e3 = _get_or_create_pcm("cond_e3_recall", "What is my name and city?", tts_p)
                pcm_f = _get_or_create_pcm("cond_f_booking", "Book a service appointment for Yash Goel on 2026-12-29 at 14:00.", tts_p)
                # Also verify audio duration of pcm_a cleanly
                wav_a = sf.info(str(Path(__file__).resolve().parent.parent / "audio_cache" / "cond_a_normal.wav")).duration

                def _run_cond(label: str, aid: str, seq: list[bytes], *, warmup: int = 0) -> list[dict[str, Any]]:
                    sess = client.post("/api/v1/sessions", headers=ah, json={"agent_id": aid}).json()
                    sid = sess["id"]
                    ticket = get_ws_ticket(client, sid, headers=ah)
                    rows: list[dict[str, Any]] = []
                    with client.websocket_connect(f"/ws/voice/{sid}") as ws:
                        ws.send_json({"type": "auth", "ticket": ticket})
                        assert ws.receive_json()["type"] == "ready"
                        assert ws.receive_json()["type"] == "listening"
                        for idx, pcm in enumerate(seq):
                            print(f"    [EXT-VOICE {model_id}] {label} turn {idx+1}/{len(seq)}", flush=True)
                            res = _stream_ws_turn(ws, pcm)
                            if idx >= warmup:
                                rows.append(res)
                    return rows

                with ResourceSampler(base_url=base_url) as mon:
                    cond_a = _summarize_ext_turns(_run_cond("A_normal", env["voice_agent_id"], [pcm_a] * (primary_reps + 1), warmup=1))
                    cond_b = _summarize_ext_turns(_run_cond("B_rag", rag_agent["id"], [pcm_b] * primary_reps))
                    cond_b["grounded_answer_rate"] = round(
                        sum(1 for t in cond_b["turns"] if "48,500" in t["response"] or "48500" in t["response"] or "24" in t["response"]) / max(1, len(cond_b["turns"])),
                        4,
                    )

                    httpx.post(f"{mock_url}/records/reset", timeout=5.0)
                    cond_c = _summarize_ext_turns(_run_cond("C_tools", tools_agent["id"], [pcm_c] * primary_reps))

                    cond_d = _summarize_ext_turns(_run_cond("D_rag_and_tools", env["agent_id"], [pcm_d] * primary_reps))
                    cond_e_turns = _run_cond("E_multi_turn", env["agent_id"], [pcm_e1, pcm_e2, pcm_e3])
                    cond_e = _summarize_ext_turns(cond_e_turns)
                    recall_txt = cond_e_turns[-1]["response"].lower() if cond_e_turns else ""
                    cond_e["memory_recall_ok"] = ("yash" in recall_txt) and ("bengaluru" in recall_txt)

                    httpx.post(f"{mock_url}/records/reset", timeout=5.0)
                    cond_f_turns = _run_cond("F_confirmation", env["agent_id"], [pcm_f])
                    pend = cond_f_turns[0]["pending_confirmations"] if cond_f_turns else []
                    recs_before = httpx.get(f"{mock_url}/records", timeout=5.0).json()["appointments"]
                    confirm_ok = False
                    if pend:
                        r_conf = client.post(
                            f"/api/v1/tool-executions/{pend[0]['execution_id']}/confirm",
                            headers=ah,
                            json={"expected_arguments_hash": pend[0].get("arguments_hash")},
                        )
                        recs_after = httpx.get(f"{mock_url}/records", timeout=5.0).json()["appointments"]
                        confirm_ok = (r_conf.status_code == 200) and (len(recs_after) == 1)
                    cond_f = {
                        **_summarize_ext_turns(cond_f_turns),
                        "pending_created": len(pend) >= 1,
                        "zero_side_effect_before_confirm": len(recs_before) == 0,
                        "confirmed_single_booking": confirm_ok,
                    }

                    # Condition G: Long accumulated context (8 turns seeded = 16 messages)
                    sess_g = client.post("/api/v1/sessions", headers=ah, json={"agent_id": env["voice_agent_id"]}).json()
                    with sf_factory() as db:
                        for i in range(8):
                            db.add(Message(session_id=UUID(sess_g["id"]), role="user", content=f"History check {i+1} about Northstar support.", created_at=utc_now()))
                            db.add(Message(session_id=UUID(sess_g["id"]), role="assistant", content=f"Acknowledged history check {i+1} cleanly.", created_at=utc_now()))
                        db.commit()
                    t_g = get_ws_ticket(client, sess_g["id"], headers=ah)
                    g_turns: list[dict[str, Any]] = []
                    with client.websocket_connect(f"/ws/voice/{sess_g['id']}") as ws_g:
                        ws_g.send_json({"type": "auth", "ticket": t_g})
                        assert ws_g.receive_json()["type"] == "ready"
                        assert ws_g.receive_json()["type"] == "listening"
                        for idx in range(5):
                            print(f"    [EXT-VOICE {model_id}] G_long_context turn {idx+1}/5", flush=True)
                            g_turns.append(_stream_ws_turn(ws_g, pcm_a))
                    cond_g = _summarize_ext_turns(g_turns)

                    # Condition I: Repeated consecutive rapid bursts back-to-back in new session
                    cond_i = _summarize_ext_turns(_run_cond("I_consecutive_5", env["voice_agent_id"], [pcm_a] * 5))

                hw_summary = mon.summarize(model_id)
                proc_rss = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
                return {
                    "model_id": model_id,
                    "num_ctx": num_ctx,
                    "stt_actual_device": stt_p.device,
                    "stt_actual_compute_type": stt_p.compute_type,
                    "cond_a_audio_duration_s": round(wav_a, 3),
                    "primary_reps": primary_reps,
                    "conditions": {
                        "A_normal": cond_a,
                        "B_rag": cond_b,
                        "C_tools": cond_c,
                        "D_rag_and_tools": cond_d,
                        "E_multi_turn": cond_e,
                        "F_confirmation": cond_f,
                        "G_long_context": cond_g,
                        "I_consecutive": cond_i,
                    },
                    "hardware_summary": hw_summary,
                    "process_rss_mb": proc_rss,
                }
            finally:
                env["cleanup"]()
    finally:
        _stop_proc(proc)
        unload_ollama_model(model_id, base_url)


def measure_dynamic_model_switching(
    *,
    num_ctx: int = 2048,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Task 16: Measure real Ollama unload/load latency switching 1.7B <-> 4B cleanly."""
    from experiments.phase510.ext.vram_probe import _ollama_chat_once

    unload_ollama_model("qwen3:1.7b", base_url)
    unload_ollama_model("qwen3:4b", base_url)
    time.sleep(1.0)

    warm_17b = _ollama_chat_once("qwen3:1.7b", "Hi.", num_ctx=num_ctx, num_predict=4, base_url=base_url)

    t0 = time.perf_counter()
    unload_ollama_model("qwen3:1.7b", base_url)
    load_4b = _ollama_chat_once("qwen3:4b", "Hi.", num_ctx=num_ctx, num_predict=4, base_url=base_url)
    switch_to_4b_s = round(time.perf_counter() - t0, 4)

    t1 = time.perf_counter()
    unload_ollama_model("qwen3:4b", base_url)
    load_17b = _ollama_chat_once("qwen3:1.7b", "Hi.", num_ctx=num_ctx, num_predict=4, base_url=base_url)
    switch_to_17b_s = round(time.perf_counter() - t1, 4)

    unload_ollama_model("qwen3:1.7b", base_url)
    return {
        "warm_1_7b_init_s": warm_17b["wall_s"],
        "switch_1_7b_to_4b_total_s": switch_to_4b_s,
        "load_4b_ollama_s": load_4b["load_s"],
        "switch_4b_to_1_7b_total_s": switch_to_17b_s,
        "load_1_7b_ollama_s": load_17b["load_s"],
    }
