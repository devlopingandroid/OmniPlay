"""Task 13: Genuine >=30-minute continuous voice workload stability & thermal test."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any
from uuid import UUID

import httpx

from backend.models.agent import Agent
from experiments.phase58_benchmark import _build_isolated_rag_tool_env
from experiments.phase59_benchmark import _start_northstar_mock, _stop_proc
from experiments.phase510.ext.voice_ext_evaluator import _extended_stats
from experiments.phase510.ext.vram_probe import ResourceSampler, sample_gpu_detailed
from experiments.phase510.model_registry import unload_ollama_model
from experiments.phase510.voice_evaluator import _get_or_create_pcm, _stream_ws_turn
from tests.conftest import get_ws_ticket


def run_long_duration_stability_test(
    model_id: str = "qwen3:4b",
    *,
    duration_seconds: float = 1800.0,
    stt_device: str = "auto",
    stt_compute_type: str = "int8",
    stt_cpu_threads: int = 4,
    num_ctx: int = 2048,
    max_safe_temp_c: float = 87.0,
    out_log_path: Path | None = None,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Run real wall-clock continuous voice workload comparing first 5m vs last 5m cleanly."""
    for m in ("qwen3:1.7b", "qwen3:4b"):
        if m != model_id:
            unload_ollama_model(m, base_url)
    time.sleep(1.0)

    proc, mock_url, port = _start_northstar_mock()
    turn_logs: list[dict[str, Any]] = []
    aborted_reason: str | None = None
    started_wall = time.monotonic()

    try:
        with tempfile.TemporaryDirectory(prefix="p510ext_stab_", ignore_cleanup_errors=True) as td:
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
            s.WS_INACTIVITY_TIMEOUT_SECONDS = 120.0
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
                manager = env["manager"]
                with env["sf"]() as db:
                    for aid in (UUID(env["agent_id"]), UUID(env["voice_agent_id"])):
                        ag = db.get(Agent, aid)
                        if ag is not None:
                            ag.llm_model = model_id
                    db.commit()

                manager.get_vad()
                manager.get_stt()
                tts_p = manager.get_tts()
                manager.get_llm()
                manager.warmup_all()

                # Mix normal, short, long, RAG, tools, and confirmation prompts across real audio
                pcm_pool = [
                    ("normal_short", env["voice_agent_id"], _get_or_create_pcm("cond_a_normal", "Hello Ava, how fast does sound travel in air?", tts_p), False),
                    ("rag_policy", env["agent_id"], _get_or_create_pcm("cond_b_rag", "What is the price and standard warranty of the Orion R7 Robotics Kit?", tts_p), False),
                    ("tool_order", env["agent_id"], _get_or_create_pcm("cond_c_tools", "Check the live shipping status of order NR-1001 please.", tts_p), False),
                    ("rag_combo", env["agent_id"], _get_or_create_pcm("cond_d_combo", "What is the Orion R7 price in policy and check order NR-1001 status?", tts_p), False),
                    ("multi_intro", env["agent_id"], _get_or_create_pcm("cond_e1_intro", "My name is Yash Goel and I am calling from Bengaluru.", tts_p), False),
                    ("confirm_book", env["agent_id"], _get_or_create_pcm("cond_f_booking", "Book a service appointment for Yash Goel on 2026-12-29 at 14:00.", tts_p), True),
                ]

                with ResourceSampler(interval_s=1.0, base_url=base_url) as mon:
                    cycle = 0
                    while (time.monotonic() - started_wall) < duration_seconds:
                        cycle += 1
                        httpx.post(f"{mock_url}/records/reset", timeout=5.0)
                        for kind, aid, pcm, is_confirm in pcm_pool:
                            elapsed = time.monotonic() - started_wall
                            if elapsed >= duration_seconds:
                                break
                            gpu_now = sample_gpu_detailed()
                            temp_now = gpu_now.get("gpu_temp_c")
                            if temp_now is not None and float(temp_now) >= max_safe_temp_c:
                                aborted_reason = f"Thermal safety stop at {temp_now}C (>= {max_safe_temp_c}C)"
                                break

                            res: dict[str, Any] = {
                                "errors": [],
                                "timed_out": False,
                                "metrics": {},
                                "pending_confirmations": [],
                            }
                            sid: str | None = None
                            try:
                                sess_resp = client.post("/api/v1/sessions", headers=ah, json={"agent_id": aid})
                                if sess_resp.status_code != 201:
                                    res["errors"] = [{"code": f"session_http_{sess_resp.status_code}", "detail": sess_resp.text}]
                                else:
                                    sid = sess_resp.json()["id"]
                                    tkt = get_ws_ticket(client, sid, headers=ah)
                                    with client.websocket_connect(f"/ws/voice/{sid}") as ws:
                                        ws.send_json({"type": "auth", "ticket": tkt})
                                        assert ws.receive_json()["type"] == "ready"
                                        assert ws.receive_json()["type"] == "listening"
                                        res = _stream_ws_turn(ws, pcm, timeout_s=90.0)
                                        if is_confirm and res["pending_confirmations"]:
                                            pend0 = res["pending_confirmations"][0]
                                            client.post(
                                                f"/api/v1/tool-executions/{pend0['execution_id']}/confirm",
                                                headers=ah,
                                                json={"expected_arguments_hash": pend0.get("arguments_hash")},
                                            )
                            except Exception as exc:
                                res["errors"] = [{"code": type(exc).__name__, "detail": str(exc)}]
                            finally:
                                if sid is not None:
                                    try:
                                        client.post(f"/api/v1/sessions/{sid}/end", headers=ah, json={"status": "completed"})
                                    except Exception:
                                        pass
                                wait_start = time.monotonic()
                                while manager.in_flight_inference_count > 0 and (time.monotonic() - wait_start) < 10.0:
                                    time.sleep(0.1)

                            t_elapsed = round(time.monotonic() - started_wall, 1)
                            hw_now = sample_gpu_detailed()
                            entry = {
                                "turn_idx": len(turn_logs) + 1,
                                "elapsed_s": t_elapsed,
                                "kind": kind,
                                "ok": not res["errors"] and not res["timed_out"],
                                "errors": res["errors"],
                                "stt_s": res["metrics"].get("stt_latency_seconds"),
                                "llm_ttft_s": res["metrics"].get("llm_ttft_seconds"),
                                "tts_first_s": res["metrics"].get("tts_first_chunk_seconds"),
                                "first_audio_sent_s": res["metrics"].get("time_to_first_audio_sent_seconds"),
                                "turn_total_s": res["metrics"].get("turn_total_seconds"),
                                "vram_used_mib": hw_now.get("vram_used_mib"),
                                "gpu_temp_c": hw_now.get("gpu_temp_c"),
                            }
                            turn_logs.append(entry)
                            if out_log_path is not None and len(turn_logs) % 5 == 0:
                                out_log_path.write_text(json.dumps({"partial_turns": turn_logs}, indent=2), encoding="utf-8")
                            if len(turn_logs) % 10 == 0:
                                print(
                                    f"  [STABILITY {model_id}] turn={len(turn_logs)} elapsed={t_elapsed}s "
                                    f"1stAudio={entry['first_audio_sent_s']}s vram={entry['vram_used_mib']}MiB temp={entry['gpu_temp_c']}C",
                                    flush=True,
                                )
                        if aborted_reason:
                            break

                total_elapsed = round(time.monotonic() - started_wall, 2)
                first_5m = [t for t in turn_logs if t["elapsed_s"] <= 300.0]
                last_5m = [t for t in turn_logs if t["elapsed_s"] >= max(0.0, total_elapsed - 300.0)]

                def _window_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
                    return {
                        "turns": len(sub),
                        "failures": sum(1 for x in sub if not x["ok"]),
                        "first_audio_sent_s": _extended_stats([float(x["first_audio_sent_s"]) for x in sub if x.get("first_audio_sent_s") is not None]),
                        "llm_ttft_s": _extended_stats([float(x["llm_ttft_s"]) for x in sub if x.get("llm_ttft_s") is not None]),
                        "tts_first_s": _extended_stats([float(x["tts_first_s"]) for x in sub if x.get("tts_first_s") is not None]),
                        "vram_used_mib": _extended_stats([float(x["vram_used_mib"]) for x in sub if x.get("vram_used_mib") is not None]),
                    }

                hw_summary = mon.summarize(model_id)
                return {
                    "model_id": model_id,
                    "actual_elapsed_s": total_elapsed,
                    "target_duration_s": duration_seconds,
                    "aborted_reason": aborted_reason,
                    "total_turns": len(turn_logs),
                    "total_failures": sum(1 for x in turn_logs if not x["ok"]),
                    "first_5_min": _window_stats(first_5m),
                    "last_5_min": _window_stats(last_5m),
                    "hardware_summary": hw_summary,
                    "turns": turn_logs,
                }
            finally:
                env["cleanup"]()
    finally:
        _stop_proc(proc)
        unload_ollama_model(model_id, base_url)
