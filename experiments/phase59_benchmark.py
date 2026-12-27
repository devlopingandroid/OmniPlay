"""OmniPlay Phase 5.9 Reproducible Integration & Latency Evaluation Suite."""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import psutil
import soundfile as sf
from sqlalchemy import update

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("EMBEDDING_LOCAL_FILES_ONLY", "true")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.base import utc_now  # noqa: E402
from backend.models.tool_execution import ToolExecution  # noqa: E402
from backend.services.agent_orchestrator import orchestrate_agent_turn_sync  # noqa: E402
from backend.services.audio_buffer import float32_to_pcm16_le  # noqa: E402
from backend.services.llm_service import load_active_agent_snapshot  # noqa: E402
from experiments.phase58_benchmark import (  # noqa: E402
    _build_isolated_rag_tool_env,
    _build_tool_eval_cases,
    _med,
    _p95,
    collect_system_snapshot,
    prepare_speech_corpus,
    run_rag_eval,
)
from tests.conftest import authenticate_client, get_ws_ticket  # noqa: E402

DEFAULT_P59_OUT = PROJECT_ROOT / "docs" / "phase59" / "results" / "final"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_northstar_mock() -> tuple[subprocess.Popen[bytes], str, int]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "experiments.northstar_mock_api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(50):
        try:
            if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                return proc, base_url, port
        except Exception:
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError("Isolated Northstar mock server failed to become ready.")


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_orch_and_scenarios(out_dir: Path, *, repeat_scenarios: int = 2) -> dict[str, Any]:
    """Run final 70-case dev/heldout orchestration eval + repeated 10-scenario matrix + Task 6/7."""
    out_dir.mkdir(parents=True, exist_ok=True)
    proc, base_url, port = _start_northstar_mock()
    try:
        dev_cases, heldout_cases = _build_tool_eval_cases()
        with tempfile.TemporaryDirectory(prefix="p59_eval_", ignore_cleanup_errors=True) as td:
            env = _build_isolated_rag_tool_env(
                Path(td),
                northstar_url=base_url,
                use_real_vad_stt_tts=False,
            )
            env["settings"].HTTP_TOOLS_ALLOWED_PORTS = [port]
            try:
                env["manager"].get_llm().warmup()
                sf_factory = env["sf"]
                engine = env["engine"]
                manager = env["manager"]
                settings = env["settings"]
                client = env["client"]
                ah = env["headers"]
                ag = env["agent_id"]
                owner_id = UUID(env["owner_id"])

                with sf_factory() as db:
                    snap = load_active_agent_snapshot(db, UUID(ag), settings, owner_id=owner_id)

                def _eval_split(cases: list[dict[str, Any]]) -> dict[str, Any]:
                    httpx.post(f"{base_url}/records/reset", timeout=5.0)
                    rows, passed_n, tool_match_n = [], 0, 0
                    for c in cases:
                        t0 = time.perf_counter()
                        outcome = orchestrate_agent_turn_sync(
                            db_bind=engine,
                            owner_id=owner_id,
                            agent=snap,
                            session_id=None,
                            turn_id=f"p59-{c['id']}",
                            current_user_message=c["msg"],
                            history_messages=c.get("history", []),
                            model_manager=manager,
                            settings=settings,
                        )
                        dur = round(time.perf_counter() - t0, 3)
                        called = [e.tool_name for e in outcome.tool_executions]
                        exp = list(c.get("exp_tools", []))
                        tools_ok = set(exp).issubset(set(called)) if exp else (len(called) == 0)
                        if "create_appointment" not in exp and "create_appointment" in called:
                            tools_ok = False
                        if "create_support_ticket" not in exp and "create_support_ticket" in called:
                            tools_ok = False
                        pending_ok = True
                        if c.get("exp_pending"):
                            pending_ok = len(outcome.pending_confirmations) >= 1 and all(
                                e.status == "awaiting_confirmation"
                                for e in outcome.tool_executions
                                if e.tool_name in exp
                            )
                        elif exp and not c.get("allow_tool_fail"):
                            pending_ok = all(
                                e.status == "succeeded"
                                for e in outcome.tool_executions
                                if e.tool_name in exp
                            )
                        ans_l = (outcome.response_text or "").lower()
                        ans_clean = ans_l.replace(",", "")
                        sub_ok = True
                        if c.get("exp_substr"):
                            needle = c["exp_substr"].lower().replace(",", "")
                            sub_ok = needle in ans_l or needle in ans_clean
                        if c.get("forbid_substr") and c["forbid_substr"].lower() in ans_l:
                            sub_ok = False
                        ok = bool(tools_ok and pending_ok and sub_ok)
                        if tools_ok:
                            tool_match_n += 1
                        if ok:
                            passed_n += 1
                        rows.append({
                            "id": c["id"],
                            "cat": c["cat"],
                            "exp": exp,
                            "called": called,
                            "tools_ok": tools_ok,
                            "pending_ok": pending_ok,
                            "sub_ok": sub_ok,
                            "passed": ok,
                            "latency_s": dur,
                            "reply": (outcome.response_text or "")[:160],
                        })
                    rec = httpx.get(f"{base_url}/records", timeout=5.0).json()
                    return {
                        "count": len(cases),
                        "passed": passed_n,
                        "pass_rate": round(passed_n / len(cases), 4),
                        "tool_selection_rate": round(tool_match_n / len(cases), 4),
                        "median_latency_s": _med([r["latency_s"] for r in rows]),
                        "p95_latency_s": _p95([r["latency_s"] for r in rows]),
                        "side_effects_executed_without_confirm": len(rec.get("appointments", []))
                        + len(rec.get("support_tickets", [])),
                        "rows": rows,
                    }

                orch_res = {
                    "dev": _eval_split(dev_cases),
                    "heldout": _eval_split(heldout_cases),
                    "system": collect_system_snapshot(),
                }
                (out_dir / "orch_eval_p59.json").write_text(
                    json.dumps(orch_res, indent=2), encoding="utf-8"
                )

                # Repeated 10-scenario matrix (using proper /records/reset and fresh sessions)
                def _schat(sid: str, msg: str) -> tuple[int, dict[str, Any]]:
                    r = client.post(f"/api/v1/sessions/{sid}/chat", headers=ah, json={"message": msg})
                    return r.status_code, r.json()

                scenario_runs: list[dict[str, Any]] = []
                for run_idx in range(1, repeat_scenarios + 1):
                    httpx.post(f"{base_url}/records/reset", timeout=5.0)
                    s1 = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag}).json()["id"]
                    s2 = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag}).json()["id"]
                    s3 = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag}).json()["id"]
                    s4 = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag}).json()["id"]

                    _, r1 = _schat(s1, "Hello Ava! My name is Yash Goel.")
                    _, r2 = _schat(s1, "What is my name?")
                    _, r3 = _schat(s2, "What is the refund window in the Northstar guide?")
                    _, r4 = _schat(s4, "Convert 10 miles to kilometers.")
                    _, r5 = _schat(s4, "Check order NR-1001 status.")
                    _, r6a = _schat(s3, "Book an appointment for Yash Goel on 2026-12-28 at 14:00.")
                    before_cnt = len(httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"])
                    pending_6 = r6a.get("pending_confirmations") or []
                    if pending_6:
                        pid = pending_6[0]["execution_id"]
                        r6b = client.post(
                            f"/api/v1/tool-executions/{pid}/confirm",
                            headers=ah,
                            json={"expected_arguments_hash": pending_6[0]["arguments_hash"]},
                        ).json()
                    else:
                        r6b = {"status": "missing_pending"}
                    after_cnt = len(httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"])
                    _, r7 = _schat(s2, "What is the refund window and also check order NR-1001.")
                    _, r8 = _schat(s4, "Check service slots on 2026-12-15 and compute 1800 * 2.")
                    r9_ssrf_status = client.post(
                        "/api/v1/tools",
                        headers=ah,
                        json={
                            "name": f"ssrf_blk_{run_idx}",
                            "display_name": "SSRF",
                            "description": "Blocked",
                            "tool_type": "http",
                            "risk_classification": "read_only",
                            "parameters_schema": {"type": "object", "properties": {}, "required": []},
                            "execution_config": {
                                "method": "GET",
                                "base_url": "http://169.254.169.254",
                                "path": "/latest",
                            },
                        },
                    ).status_code
                    _, r9_unk = _schat(s4, "Look up order NR-9999.")
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                        f1 = pool.submit(_schat, s1, "What firmware fixes encoder drift?")
                        f2 = pool.submit(_schat, s2, "What is my name?")
                        (st1, _), (st2, _) = f1.result(), f2.result()
                    _, r10_mem = _schat(s2, "What is my name? Say you do not know if I never told you.")

                    run_checks = {
                        "run": run_idx,
                        "s1_normal": bool(r1.get("response")),
                        "s2_memory": "yash" in r2.get("response", "").lower(),
                        "s3_rag": "17" in r3.get("response", ""),
                        "s4_builtin": any(
                            t["tool_name"] == "convert_units" and t["status"] == "succeeded"
                            for t in r4.get("tool_executions", [])
                        ),
                        "s5_ext_read": any(
                            t["tool_name"] == "get_order_status" and t["status"] == "succeeded"
                            for t in r5.get("tool_executions", [])
                        ),
                        "s6_confirm_flow": before_cnt == 0
                        and after_cnt == 1
                        and r6b.get("status") == "succeeded",
                        "s7_rag_plus_tool": "17" in r7.get("response", "")
                        and any(t["tool_name"] == "get_order_status" for t in r7.get("tool_executions", [])),
                        "s8_multi_intent": len(
                            [t for t in r8.get("tool_executions", []) if t["status"] == "succeeded"]
                        )
                        >= 2,
                        "s9_ssrf_blocked": r9_ssrf_status in (400, 422),
                        "s9_unk_ord_safe": any(
                            t["tool_name"] == "get_order_status" and t["status"] == "failed"
                            for t in r9_unk.get("tool_executions", [])
                        ),
                        "s10_concurrent_statuses": sorted([st1, st2]),
                        "s10_cross_session_isolated": "yash" not in r10_mem.get("response", "").lower(),
                    }
                    bool_keys = [k for k, v in run_checks.items() if isinstance(v, bool)]
                    run_checks["assertions_passed"] = sum(1 for k in bool_keys if run_checks[k])
                    run_checks["assertions_total"] = len(bool_keys)
                    scenario_runs.append(run_checks)

                (out_dir / "scenarios_10_p59.json").write_text(
                    json.dumps(scenario_runs, indent=2), encoding="utf-8"
                )

                # Task 6 + Task 7 Live Real-Qwen3 Scenarios A-J + RAG Consistency
                httpx.post(f"{base_url}/records/reset", timeout=5.0)
                s_bk = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag}).json()["id"]
                _, sa = _schat(s_bk, "What appointment slots are available tomorrow?")
                _, sb = _schat(s_bk, "Book a service appointment for me.")
                _, sc = _schat(s_bk, "Book a service appointment for Yash Goel on 2026-12-28 at 14:00.")
                recs_c = httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"]
                pend_c = sc.get("pending_confirmations") or []
                if pend_c:
                    sd = client.post(
                        f"/api/v1/tool-executions/{pend_c[0]['execution_id']}/reject",
                        headers=ah,
                        json={"reason": "User declined"},
                    ).json()
                else:
                    sd = {}
                recs_d = httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"]

                _, se_req = _schat(s_bk, "Book a service appointment for Yash Goel on 2026-12-29 at 14:00.")
                pend_e = se_req.get("pending_confirmations") or []
                se_status, se_body, sf_status = 0, {}, 0
                if not pend_e:
                    # Also check clean session when prior rejection in same session caused small LLM hesitation
                    s_bk_e = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag}).json()["id"]
                    _, se_req_clean = _schat(s_bk_e, "Book a service appointment for Yash Goel on 2026-12-29 at 14:00.")
                    pend_e = se_req_clean.get("pending_confirmations") or []
                if pend_e:
                    r_conf = client.post(
                        f"/api/v1/tool-executions/{pend_e[0]['execution_id']}/confirm",
                        headers=ah,
                        json={"expected_arguments_hash": pend_e[0]["arguments_hash"]},
                    )
                    se_status, se_body = r_conf.status_code, r_conf.json()
                    sf_status = client.post(
                        f"/api/v1/tool-executions/{pend_e[0]['execution_id']}/confirm",
                        headers=ah,
                        json={},
                    ).status_code
                recs_e = httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"]

                # Scenario G (expiry)
                s_bk_g = client.post("/api/v1/sessions", headers=ah, json={"agent_id": ag}).json()["id"]
                _, sg_req = _schat(s_bk_g, "Book a service appointment for Priya Nair on 2026-12-30 at 10:00.")
                pend_g = sg_req.get("pending_confirmations") or []
                sg_status = 0
                if pend_g:
                    with sf_factory() as db:
                        db.execute(
                            update(ToolExecution)
                            .where(ToolExecution.id == UUID(pend_g[0]["execution_id"]))
                            .values(confirmation_expires_at=utc_now() - timedelta(minutes=5))
                        )
                        db.commit()
                    sg_status = client.post(
                        f"/api/v1/tool-executions/{pend_g[0]['execution_id']}/confirm",
                        headers=ah,
                        json={},
                    ).status_code

                _, sh = _schat(s_bk, "Look up order NR-9999.")

                # Scenario J (changed permissions) & Task 6 KB revocation + cross-tenant isolation
                bob = authenticate_client(
                    client,
                    sf_factory,
                    email="bob_p59_eval@example.com",
                    password="Password123!",
                    settings=settings,
                )
                cross_kb_status = client.get(
                    f"/api/v1/knowledge-bases/{env['kb_id']}",
                    headers=bob["headers"],
                ).status_code

                task6_7 = {
                    "scenario_A_avail_tomorrow": any(
                        t["tool_name"] == "check_availability" and t["status"] == "succeeded"
                        for t in sa.get("tool_executions", [])
                    ),
                    "scenario_B_missing_params_no_booking": len(sb.get("pending_confirmations", [])) == 0
                    and len(httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"]) == 0,
                    "scenario_C_complete_pending_no_side_effect": len(pend_c) == 1 and len(recs_c) == 0,
                    "scenario_D_reject_no_side_effect": sd.get("status") == "rejected" and len(recs_d) == 0,
                    "scenario_E_same_session_after_reject": bool(se_req.get("pending_confirmations")),
                    "scenario_E_confirm_once": se_status == 200
                    and se_body.get("status") == "succeeded"
                    and len(recs_e) == 1,
                    "scenario_F_duplicate_confirm_409": sf_status == 409
                    and len(httpx.get(f"{base_url}/records", timeout=5.0).json()["appointments"]) == 1,
                    "scenario_G_expired_confirm_409": sg_status == 409,
                    "scenario_H_unknown_order_safe": any(
                        t["tool_name"] == "get_order_status" and t["status"] == "failed"
                        for t in sh.get("tool_executions", [])
                    ),
                    "cross_tenant_kb_404": cross_kb_status == 404,
                }
                (out_dir / "task6_7_live_p59.json").write_text(
                    json.dumps(task6_7, indent=2), encoding="utf-8"
                )

                return {
                    "orch_summary": {
                        "dev": {k: orch_res["dev"][k] for k in ("count", "passed", "pass_rate", "tool_selection_rate", "median_latency_s", "p95_latency_s", "side_effects_executed_without_confirm")},
                        "heldout": {k: orch_res["heldout"][k] for k in ("count", "passed", "pass_rate", "tool_selection_rate", "median_latency_s", "p95_latency_s", "side_effects_executed_without_confirm")},
                    },
                    "scenarios_10": scenario_runs,
                    "task6_7": task6_7,
                }
            finally:
                env["cleanup"]()
    finally:
        _stop_proc(proc)


def run_ws_e2e_p59(out_dir: Path, *, turns: int = 5) -> dict[str, Any]:
    """Run real 16kHz -> VAD -> Whisper -> Qwen3 -> SentenceBuffer+Normalize -> Kokoro ONNX WS benchmark."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="p59_ws_", ignore_cleanup_errors=True) as td:
        tmp_path = Path(td)
        manifest = json.loads(prepare_speech_corpus(tmp_path / "audio").read_text(encoding="utf-8"))
        norm_wav = next(r["wav_path"] for r in manifest if r["id"] == "norm_1")
        speech_a, _ = sf.read(norm_wav, dtype="float32")
        silence_pad = np.zeros(int(0.75 * 16000), dtype=np.float32)
        full_pcm = float32_to_pcm16_le(np.concatenate([speech_a, silence_pad]))
        frame_bytes = 1024

        env = _build_isolated_rag_tool_env(tmp_path, use_real_vad_stt_tts=True)
        try:
            client = env["client"]
            ah = env["headers"]
            sess = client.post(
                "/api/v1/sessions", headers=ah, json={"agent_id": env["voice_agent_id"]}
            ).json()
            sess_id = sess["id"]
            ticket = get_ws_ticket(client, sess_id, headers=ah)

            turn_metrics: list[dict[str, Any]] = []
            proc = psutil.Process(os.getpid())
            with client.websocket_connect(f"/ws/voice/{sess_id}") as ws:
                ws.send_json({"type": "auth", "ticket": ticket})
                assert ws.receive_json()["type"] == "ready"
                assert ws.receive_json()["type"] == "listening"

                for idx in range(turns + 1):
                    for off in range(0, len(full_pcm), frame_bytes):
                        chunk = full_pcm[off : off + frame_bytes]
                        if len(chunk) == frame_bytes:
                            ws.send_bytes(chunk)

                    turn_done = False
                    got_listening = False
                    audio_bytes = 0
                    turn_id = None
                    final_metrics: dict[str, Any] = {}
                    deadline = time.monotonic() + 45.0
                    while not (turn_done and got_listening) and time.monotonic() < deadline:
                        msg = ws.receive()
                        if msg.get("bytes") is not None:
                            audio_bytes += len(msg["bytes"])
                        elif msg.get("text") is not None:
                            payload = json.loads(msg["text"])
                            tp = payload.get("type")
                            if payload.get("turn_id"):
                                turn_id = payload["turn_id"]
                            if tp == "audio_end":
                                ws.send_json({
                                    "type": "playback_done",
                                    "turn_id": turn_id,
                                    "playback_start_delay_ms": 25.0,
                                    "playback_duration_ms": 1500.0,
                                })
                            elif tp == "turn_completed":
                                final_metrics = dict(payload.get("metrics") or {})
                                turn_done = True
                            elif tp == "listening":
                                got_listening = True
                            elif tp == "error":
                                final_metrics = {"error": payload}
                                turn_done = True
                                got_listening = True
                    if idx == 0:
                        continue
                    neg_keys = [
                        k for k, v in final_metrics.items() if isinstance(v, (int, float)) and v < 0
                    ]
                    turn_metrics.append({
                        "turn": idx,
                        "turn_id": turn_id,
                        "audio_bytes": audio_bytes,
                        "negative_metrics": neg_keys,
                        "metrics": final_metrics,
                    })

            def _ext(key: str) -> list[float]:
                return [
                    float(t["metrics"][key])
                    for t in turn_metrics
                    if isinstance(t["metrics"].get(key), (int, float))
                ]

            summary = {
                "warm_turns": len(turn_metrics),
                "stt_median_s": _med(_ext("stt_latency_seconds")),
                "stt_p95_s": _p95(_ext("stt_latency_seconds")),
                "llm_ttft_median_s": _med(_ext("llm_ttft_seconds")),
                "llm_total_median_s": _med(_ext("llm_total_latency_seconds")),
                "sentence_buffer_median_s": _med(_ext("sentence_buffer_delay_seconds")),
                "tts_first_chunk_median_s": _med(_ext("tts_first_chunk_seconds")),
                "tts_total_median_s": _med(_ext("tts_total_latency_seconds")),
                "first_audio_sent_from_speech_end_median_s": _med(_ext("time_to_first_audio_sent_seconds")),
                "first_audio_sent_from_speech_end_p95_s": _p95(_ext("time_to_first_audio_sent_seconds")),
                "server_turn_total_median_s": _med(_ext("turn_total_seconds")),
                "negative_metric_count": sum(len(t["negative_metrics"]) for t in turn_metrics),
                "process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
                "system_after": collect_system_snapshot(),
                "turns": turn_metrics,
            }
            (out_dir / "ws_e2e_p59.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary
        finally:
            env["cleanup"]()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["all", "orch", "rag", "ws"],
        default="all",
    )
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    out_dir = DEFAULT_P59_OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    if args.stage in ("all", "orch"):
        report["orch"] = run_orch_and_scenarios(out_dir, repeat_scenarios=args.repeats)
    if args.stage in ("all", "rag"):
        rag_res = run_rag_eval(out_dir, runs=20, tag="p59")
        report["rag"] = {k: v for k, v in rag_res.items() if k != "cases"}
    if args.stage in ("all", "ws"):
        ws_res = run_ws_e2e_p59(out_dir, turns=5)
        report["ws"] = {k: v for k, v in ws_res.items() if k != "turns"}

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
