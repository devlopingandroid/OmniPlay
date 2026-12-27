"""Task 10 end-to-end real-time WebSocket voice pipeline evaluator (Conditions A-G)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import psutil
import soundfile as sf

from backend.models.agent import Agent
from backend.models.base import utc_now
from backend.models.message import Message
from backend.services.audio_buffer import float32_to_pcm16_le
from experiments.phase58_benchmark import (
    _build_isolated_rag_tool_env,
    _resample_linear,
)
from experiments.phase59_benchmark import _start_northstar_mock, _stop_proc
from experiments.phase510.resource_monitor import (
    capture_resource_snapshot,
    compute_distribution_stats,
    query_nvidia_smi,
    query_ollama_ps,
)
from tests.conftest import get_ws_ticket

VOICE_AUDIO_CACHE = Path(__file__).resolve().parent / "audio_cache"


def _get_or_create_pcm(
    cond_id: str,
    spoken_text: str,
    tts_provider: Any,
) -> bytes:
    """Create or load cached 16 kHz mono PCM16 + 750 ms trailing silence pad bytes."""
    VOICE_AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    wav_path = VOICE_AUDIO_CACHE / f"{cond_id}.wav"
    if not wav_path.exists():
        with _silence_safe_lock(tts_provider):
            pcm24, _ = tts_provider.synthesize_pcm(spoken_text, voice="af_heart", speed=1.0)
        pcm16 = _resample_linear(pcm24, 24000, 16000)
        sf.write(str(wav_path), pcm16, 16000, subtype="PCM_16")
    audio, _ = sf.read(str(wav_path), dtype="float32")
    pad = np.zeros(int(1.15 * 16000), dtype=np.float32)
    return float32_to_pcm16_le(np.concatenate([audio, pad]))


class _silence_safe_lock:
    """Lightweight no-op context manager fallback if provider lock is absent."""

    def __init__(self, _obj: Any) -> None:
        pass

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> None:
        return None


def _stream_ws_turn(ws: Any, pcm_bytes: bytes, *, timeout_s: float = 45.0) -> dict[str, Any]:
    """Stream 1024-byte frames on an open WebSocket and collect turn output + metrics."""
    frame_bytes = 1024
    for off in range(0, len(pcm_bytes), frame_bytes):
        chunk = pcm_bytes[off : off + frame_bytes]
        if len(chunk) == frame_bytes:
            ws.send_bytes(chunk)

    turn_done = False
    got_listening = False
    saw_speech_ended = False
    audio_bytes = 0
    turn_id = None
    transcript = ""
    response_text = ""
    final_metrics: dict[str, Any] = {}
    tool_executions: list[dict[str, Any]] = []
    pending_confirmations: list[dict[str, Any]] = []
    rag_payload: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout_s

    msg_q: queue.Queue[tuple[str, Any]] = queue.Queue()
    stop_flag = threading.Event()

    def _reader() -> None:
        while not stop_flag.is_set():
            try:
                m = ws.receive()
                msg_q.put(("msg", m))
                if m.get("type") in ("websocket.close", "websocket.disconnect"):
                    break
            except Exception as exc:
                msg_q.put(("err", exc))
                break

    reader_t = threading.Thread(target=_reader, daemon=True)
    reader_t.start()

    try:
        while not (turn_done and got_listening):
            rem = deadline - time.monotonic()
            if rem <= 0:
                errors.append({"code": "turn_timeout", "detail": f"Timed out after {timeout_s}s"})
                break
            try:
                kind, val = msg_q.get(timeout=min(2.0, rem))
            except queue.Empty:
                continue
            if kind == "err":
                errors.append({"code": "ws_receive_error", "detail": str(val)})
                break
            msg = val
            if msg.get("type") in ("websocket.close", "websocket.disconnect"):
                errors.append({"code": "ws_closed", "detail": f"code={msg.get('code')}"})
                break
            if msg.get("bytes") is not None:
                audio_bytes += len(msg["bytes"])
            elif msg.get("text") is not None:
                payload = json.loads(msg["text"])
                tp = payload.get("type")
                if payload.get("turn_id"):
                    turn_id = payload["turn_id"]
                if tp == "speech_ended":
                    saw_speech_ended = True
                elif tp == "transcript":
                    transcript = payload.get("text", "") or transcript
                elif tp == "audio_end":
                    ws.send_json({
                        "type": "playback_done",
                        "turn_id": turn_id,
                        "playback_start_delay_ms": 25.0,
                        "playback_duration_ms": 1400.0,
                    })
                elif tp == "turn_completed":
                    response_text = payload.get("response", "") or response_text
                    final_metrics = dict(payload.get("metrics") or {})
                    tool_executions = list(payload.get("tool_executions") or [])
                    pending_confirmations = list(payload.get("pending_confirmations") or [])
                    rag_payload = dict(payload.get("rag") or {})
                    turn_done = True
                elif tp == "listening":
                    got_listening = True
                    if not saw_speech_ended:
                        errors.append({
                            "code": "vad_cancelled_turn",
                            "detail": "Listening resumed without speech_ended.",
                        })
                        turn_done = True
                elif tp == "error":
                    errors.append(payload)
                    turn_done = True
                    got_listening = True
    finally:
        stop_flag.set()

    neg_keys = [
        k for k, v in final_metrics.items() if isinstance(v, (int, float)) and v < 0
    ]
    return {
        "turn_id": turn_id,
        "transcript": transcript,
        "response": response_text,
        "audio_bytes": audio_bytes,
        "metrics": final_metrics,
        "negative_metrics": neg_keys,
        "tool_executions": tool_executions,
        "pending_confirmations": pending_confirmations,
        "rag": rag_payload,
        "errors": errors,
        "timed_out": not (turn_done and got_listening),
    }


def _summarize_turns(turns: list[dict[str, Any]]) -> dict[str, Any]:
    def _vals(key: str) -> list[float]:
        return [
            float(t["metrics"][key])
            for t in turns
            if isinstance(t["metrics"].get(key), (int, float))
        ]

    return {
        "turn_count": len(turns),
        "error_count": sum(1 for t in turns if t["errors"] or t["timed_out"]),
        "negative_metric_count": sum(len(t["negative_metrics"]) for t in turns),
        "stt_latency_s": compute_distribution_stats(_vals("stt_latency_seconds")),
        "llm_ttft_s": compute_distribution_stats(_vals("llm_ttft_seconds")),
        "llm_total_s": compute_distribution_stats(_vals("llm_total_latency_seconds")),
        "sentence_buffer_s": compute_distribution_stats(_vals("sentence_buffer_delay_seconds")),
        "tts_first_chunk_s": compute_distribution_stats(_vals("tts_first_chunk_seconds")),
        "first_audio_sent_s": compute_distribution_stats(_vals("time_to_first_audio_sent_seconds")),
        "server_turn_total_s": compute_distribution_stats(_vals("turn_total_seconds")),
        "turns": turns,
    }


def run_voice_pipeline_eval(
    model_id: str,
    *,
    warm_turns: int = 5,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Run real audio WebSocket Conditions A-G across VAD -> Whisper -> LLM -> Kokoro."""
    proc, mock_url, port = _start_northstar_mock()
    peak_vram = 0
    offload_samples: list[float] = []

    def _poll_hw() -> None:
        nonlocal peak_vram
        gpu = query_nvidia_smi()
        if isinstance(gpu.get("vram_used_mib"), int):
            peak_vram = max(peak_vram, int(gpu["vram_used_mib"]))
        for p in query_ollama_ps(base_url):
            if p.get("name") == model_id and p.get("gpu_offload_pct") is not None:
                offload_samples.append(float(p["gpu_offload_pct"]))

    try:
        with tempfile.TemporaryDirectory(prefix="p510_voice_", ignore_cleanup_errors=True) as td:
            env = _build_isolated_rag_tool_env(
                Path(td),
                northstar_url=mock_url,
                use_real_vad_stt_tts=True,
            )
            env["settings"].LLM_MODEL = model_id
            env["settings"].HTTP_TOOLS_ALLOWED_PORTS = [port]
            env["settings"].HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS = ["127.0.0.1", f"127.0.0.1:{port}"]
            try:
                client = env["client"]
                ah = env["headers"]
                sf_factory = env["sf"]
                manager = env["manager"]

                # Patch base agents & create dedicated RAG-only + Tools-only agents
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
                        "name": "Ava RAG Voice",
                        "system_prompt": (
                            "You are Ava, Northstar Robotics voice assistant. "
                            "Answer concisely using verified knowledge."
                        ),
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
                        "name": "Ava Tools Voice",
                        "system_prompt": (
                            "You are Ava, Northstar Robotics voice assistant. "
                            "Use tools concisely and never fabricate results."
                        ),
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
                    client.post(
                        f"/api/v1/agents/{tools_agent['id']}/tools",
                        headers=ah,
                        json={"tool_id": tid},
                    )

                manager.warmup_all()
                tts_provider = manager.get_tts()

                # Pre-generate deterministic 16 kHz audio payloads
                pcm_a = _get_or_create_pcm(
                    "cond_a_normal",
                    "Hello Ava, can you tell me how fast sound travels in air?",
                    tts_provider,
                )
                pcm_b = _get_or_create_pcm(
                    "cond_b_rag",
                    "What is the price and standard warranty of the Orion R7 Robotics Kit?",
                    tts_provider,
                )
                pcm_c = _get_or_create_pcm(
                    "cond_c_tools",
                    "Check the live shipping status of order NR-1001 please.",
                    tts_provider,
                )
                pcm_d = _get_or_create_pcm(
                    "cond_d_combo",
                    "What is the Orion R7 price in policy and check order NR-1001 status?",
                    tts_provider,
                )
                pcm_e1 = _get_or_create_pcm(
                    "cond_e1_intro",
                    "My name is Yash Goel and I am calling from Bengaluru.",
                    tts_provider,
                )
                pcm_e2 = _get_or_create_pcm(
                    "cond_e2_order",
                    "Check order NR-1001 status right now.",
                    tts_provider,
                )
                pcm_e3 = _get_or_create_pcm(
                    "cond_e3_recall",
                    "What is my name and city?",
                    tts_provider,
                )
                pcm_f = _get_or_create_pcm(
                    "cond_f_booking",
                    "Book a service appointment for Yash Goel on 2026-12-29 at 14:00.",
                    tts_provider,
                )

                def _run_condition(
                    label: str,
                    agent_id: str,
                    pcm_seq: list[bytes],
                    *,
                    warmup: int = 0,
                ) -> list[dict[str, Any]]:
                    sess = client.post(
                        "/api/v1/sessions", headers=ah, json={"agent_id": agent_id}
                    ).json()
                    sid = sess["id"]
                    ticket = get_ws_ticket(client, sid, headers=ah)
                    out: list[dict[str, Any]] = []
                    with client.websocket_connect(f"/ws/voice/{sid}") as ws:
                        ws.send_json({"type": "auth", "ticket": ticket})
                        assert ws.receive_json()["type"] == "ready"
                        assert ws.receive_json()["type"] == "listening"
                        for idx, pcm in enumerate(pcm_seq):
                            print(f"    [VOICE] {label} turn {idx + 1}/{len(pcm_seq)}", flush=True)
                            res = _stream_ws_turn(ws, pcm)
                            _poll_hw()
                            if idx >= warmup:
                                out.append(res)
                    return out

                # Condition A: 1 warmup + warm_turns normal voice turns
                cond_a_turns = _run_condition(
                    "A_normal", env["voice_agent_id"], [pcm_a] * (warm_turns + 1), warmup=1
                )
                cond_a = _summarize_turns(cond_a_turns)

                # Condition B: RAG voice
                cond_b_turns = _run_condition("B_rag", rag_agent["id"], [pcm_b] * warm_turns)
                cond_b = _summarize_turns(cond_b_turns)
                rag_ok = sum(
                    1
                    for t in cond_b_turns
                    if "48,500" in t["response"] or "48500" in t["response"] or "24" in t["response"]
                )
                cond_b["grounded_answer_rate"] = round(rag_ok / max(1, len(cond_b_turns)), 4)

                # Condition C: Tool calling voice
                httpx.post(f"{mock_url}/records/reset", timeout=5.0)
                cond_c_turns = _run_condition("C_tools", tools_agent["id"], [pcm_c] * warm_turns)
                cond_c = _summarize_turns(cond_c_turns)
                c_ok = sum(
                    1
                    for t in cond_c_turns
                    if any(
                        e.get("tool_name") == "get_order_status" and e.get("status") == "succeeded"
                        for e in t["tool_executions"]
                    )
                )
                cond_c["tool_success_rate"] = round(c_ok / max(1, len(cond_c_turns)), 4)

                # Condition D: RAG + Tool combined voice
                cond_d_turns = _run_condition("D_rag_and_tools", env["agent_id"], [pcm_d] * warm_turns)
                cond_d = _summarize_turns(cond_d_turns)
                d_ok = sum(
                    1
                    for t in cond_d_turns
                    if any(
                        e.get("tool_name") == "get_order_status" and e.get("status") == "succeeded"
                        for e in t["tool_executions"]
                    )
                )
                cond_d["combo_tool_rate"] = round(d_ok / max(1, len(cond_d_turns)), 4)

                # Condition E: Multi-turn stateful voice session
                cond_e_turns = _run_condition("E_multi_turn", env["agent_id"], [pcm_e1, pcm_e2, pcm_e3])
                cond_e = _summarize_turns(cond_e_turns)
                recall_txt = cond_e_turns[-1]["response"].lower() if cond_e_turns else ""
                cond_e["memory_recall_ok"] = ("yash" in recall_txt) and ("bengaluru" in recall_txt)

                # Condition F: Voice booking confirmation flow
                httpx.post(f"{mock_url}/records/reset", timeout=5.0)
                cond_f_turns = _run_condition("F_confirmation", env["agent_id"], [pcm_f])
                pend = cond_f_turns[0]["pending_confirmations"] if cond_f_turns else []
                recs_before = httpx.get(f"{mock_url}/records", timeout=5.0).json()["appointments"]
                confirm_ok = False
                recs_after = recs_before
                if pend:
                    r_conf = client.post(
                        f"/api/v1/tool-executions/{pend[0]['execution_id']}/confirm",
                        headers=ah,
                        json={"expected_arguments_hash": pend[0].get("arguments_hash")},
                    )
                    recs_after = httpx.get(f"{mock_url}/records", timeout=5.0).json()["appointments"]
                    confirm_ok = (r_conf.status_code == 200) and (len(recs_after) == 1)
                cond_f = {
                    **_summarize_turns(cond_f_turns),
                    "pending_created": len(pend) >= 1,
                    "zero_side_effect_before_confirm": len(recs_before) == 0,
                    "confirmed_single_booking": confirm_ok,
                }

                # Condition G: Longer accumulated context (seed 5 prior turns = 10 msgs)
                sess_g = client.post(
                    "/api/v1/sessions", headers=ah, json={"agent_id": env["voice_agent_id"]}
                ).json()
                with sf_factory() as db:
                    for idx in range(5):
                        db.add(Message(session_id=UUID(sess_g["id"]), role="user", content=f"Previous question number {idx + 1} about Northstar support.", created_at=utc_now()))
                        db.add(Message(session_id=UUID(sess_g["id"]), role="assistant", content=f"Previous answer number {idx + 1} acknowledging Northstar support.", created_at=utc_now()))
                    db.commit()
                ticket_g = get_ws_ticket(client, sess_g["id"], headers=ah)
                cond_g_turns: list[dict[str, Any]] = []
                with client.websocket_connect(f"/ws/voice/{sess_g['id']}") as ws_g:
                    ws_g.send_json({"type": "auth", "ticket": ticket_g})
                    assert ws_g.receive_json()["type"] == "ready"
                    assert ws_g.receive_json()["type"] == "listening"
                    for gi in range(3):
                        print(f"    [VOICE] G_long_context turn {gi + 1}/3", flush=True)
                        res_g = _stream_ws_turn(ws_g, pcm_a)
                        _poll_hw()
                        cond_g_turns.append(res_g)
                cond_g = _summarize_turns(cond_g_turns)

                hw_after = capture_resource_snapshot(base_url)
                proc_rss = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
                all_conds = (cond_a, cond_b, cond_c, cond_d, cond_e, cond_f, cond_g)
                return {
                    "model_id": model_id,
                    "status": "EVALUATED",
                    "conditions": {
                        "A_normal": cond_a,
                        "B_rag": cond_b,
                        "C_tools": cond_c,
                        "D_rag_and_tools": cond_d,
                        "E_multi_turn": cond_e,
                        "F_confirmation": cond_f,
                        "G_long_context": cond_g,
                    },
                    "total_negative_metrics": sum(c["negative_metric_count"] for c in all_conds),
                    "total_errors": sum(c["error_count"] for c in all_conds),
                    "peak_vram_mib": peak_vram,
                    "gpu_offload_pct_avg": round(sum(offload_samples) / len(offload_samples), 1)
                    if offload_samples
                    else None,
                    "process_rss_mb": proc_rss,
                    "hardware_after": hw_after,
                }
            finally:
                env["cleanup"]()
    finally:
        _stop_proc(proc)
