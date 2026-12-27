"""Phase 5.9 regression tests for booking confirmation lifecycle, edge failures, and permissions."""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any
from uuid import UUID

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import update
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.models.base import utc_now
from backend.models.tool_execution import ToolExecution
from backend.services.ingestion_manager import IngestionManager
from backend.services.knowledge_cache import reset_shared_knowledge_cache
from backend.services.model_manager import ModelManager, get_model_manager
from backend.services.session_service import SessionLockManager
from backend.services.websocket_manager import WebSocketManager
from tests.conftest import authenticate_client, upgrade_temp_db


class _BookingScriptLLM:
    """Deterministic LLM script reproducing complete booking vs availability vs unknown order."""

    def __init__(self) -> None:
        self.health_state = "ready"

    def health(self) -> dict[str, Any]:
        return {"status": self.health_state}

    def generate_with_tools(self, *, messages, tools, model, **kwargs):
        latest_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        ).lower()
        tool_msgs = [m for m in messages if m.get("role") == "tool"]

        if tool_msgs:
            last_tool = tool_msgs[-1]["content"]
            if "404" in last_tool or "failed" in last_tool:
                return {"role": "assistant", "content": "I could not find that order ID."}, {
                    "ttft_seconds": 0.01,
                    "total_latency_seconds": 0.01,
                }
            return {"role": "assistant", "content": f"Checked tool output: {last_tool[:80]}"}, {
                "ttft_seconds": 0.01,
                "total_latency_seconds": 0.01,
            }

        if "book" in latest_user and "yash goel" in latest_user and "14:00" in latest_user:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_bk_1",
                        "function": {
                            "name": "create_appointment",
                            "arguments": {
                                "customer_name": "Yash Goel",
                                "date": "2026-12-28",
                                "time": "14:00",
                            },
                        },
                    }
                ],
            }, {"ttft_seconds": 0.01, "total_latency_seconds": 0.01}

        if "order nr-9999" in latest_user:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_ord_404",
                        "function": {"name": "get_order_status", "arguments": {"order_id": "NR-9999"}},
                    }
                ],
            }, {"ttft_seconds": 0.01, "total_latency_seconds": 0.01}

        if "slow booking" in latest_user:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_slow_1",
                        "function": {
                            "name": "slow_appointment",
                            "arguments": {
                                "customer_name": "Yash Goel",
                                "date": "2026-12-28",
                                "time": "14:00",
                            },
                        },
                    }
                ],
            }, {"ttft_seconds": 0.01, "total_latency_seconds": 0.01}

        return {"role": "assistant", "content": "Please provide your name, date, and time."}, {
            "ttft_seconds": 0.01,
            "total_latency_seconds": 0.01,
        }


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def northstar_confirmation_env(tmp_path: Path):
    """Run an isolated Northstar mock HTTP server alongside an isolated DB + TestClient."""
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
    ready = False
    for _ in range(50):
        try:
            if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.1)
    assert ready, "Isolated Northstar mock server failed to start for test."

    reset_shared_knowledge_cache()
    db_url = f"sqlite:///{tmp_path / 'p59_confirm.db'}"
    upgrade_temp_db(db_url)
    settings = Settings(
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="c" * 48,
        CREDENTIAL_ENCRYPTION_KEY=Fernet.generate_key().decode("ascii"),
        HTTP_TOOLS_REQUIRE_HTTPS=False,
        HTTP_TOOLS_ALLOW_HOSTS=["127.0.0.1"],
        HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS=["127.0.0.1", f"127.0.0.1:{port}"],
        HTTP_TOOLS_ALLOWED_PORTS=[port],
        RATE_LIMIT_ENABLED=False,
    )
    engine = create_db_engine(db_url)
    sf = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    manager = ModelManager(settings)
    manager._llm = _BookingScriptLLM()  # type: ignore[assignment]
    ing = IngestionManager(db_bind=engine, settings=settings, model_manager=manager)

    def _db_dep():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db_dep
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_model_manager] = lambda: manager

    tc = TestClient(app)
    client = tc.__enter__()
    app.state.model_manager = manager
    app.state.ingestion_manager = ing
    app.state.session_lock_manager = SessionLockManager()
    app.state.ws_manager = WebSocketManager()

    alice = authenticate_client(client, sf, email="alice.p59@example.com", password="Password123!", settings=settings)
    bob = authenticate_client(client, sf, email="bob.p59@example.com", password="Password123!", settings=settings)

    try:
        yield {
            "client": client,
            "sf": sf,
            "base_url": base_url,
            "alice_h": alice["headers"],
            "bob_h": bob["headers"],
        }
    finally:
        tc.__exit__(None, None, None)
        reset_shared_knowledge_cache()
        manager.shutdown()
        app.dependency_overrides.clear()
        engine.dispose()
        proc.terminate()
        proc.wait(timeout=5)


def test_confirmation_workflows_confirm_reject_duplicate_expiry_perm_and_timeout(
    northstar_confirmation_env: dict[str, Any],
) -> None:
    """Verify full Scenarios C-J against live isolated Northstar mock HTTP API."""
    c: TestClient = northstar_confirmation_env["client"]
    sf = northstar_confirmation_env["sf"]
    base_url = northstar_confirmation_env["base_url"]
    ah = northstar_confirmation_env["alice_h"]
    bh = northstar_confirmation_env["bob_h"]

    appt_tool = c.post(
        "/api/v1/tools",
        headers=ah,
        json={
            "name": "create_appointment",
            "display_name": "Book Service Appointment",
            "description": "Book service appointment.",
            "tool_type": "http",
            "risk_classification": "side_effect",
            "requires_confirmation": True,
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": "string"},
                    "date": {"type": "string"},
                    "time": {"type": "string"},
                },
                "required": ["customer_name", "date", "time"],
            },
            "execution_config": {"method": "POST", "base_url": base_url, "path": "/appointments"},
        },
    ).json()
    ord_tool = c.post(
        "/api/v1/tools",
        headers=ah,
        json={
            "name": "get_order_status",
            "display_name": "Order Lookup",
            "description": "Look up order status.",
            "tool_type": "http",
            "risk_classification": "read_only",
            "requires_confirmation": False,
            "parameters_schema": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
            "execution_config": {"method": "GET", "base_url": base_url, "path": "/orders/{order_id}"},
        },
    ).json()
    slow_tool = c.post(
        "/api/v1/tools",
        headers=ah,
        json={
            "name": "slow_appointment",
            "display_name": "Slow Timeout Booking",
            "description": "Simulates ambiguous side-effect timeout.",
            "tool_type": "http",
            "risk_classification": "side_effect",
            "requires_confirmation": True,
            "timeout_seconds": 0.5,
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": "string"},
                    "date": {"type": "string"},
                    "time": {"type": "string"},
                },
                "required": ["customer_name", "date", "time"],
            },
            "execution_config": {
                "method": "GET",
                "base_url": base_url,
                "path": "/fault/timeout",
                "static_query": {"seconds": "2.0"},
            },
        },
    ).json()

    agent = c.post(
        "/api/v1/agents",
        headers=ah,
        json={
            "name": "Ava Booking QA",
            "system_prompt": "You are Ava.",
            "tools_enabled": True,
            "tool_execution_policy": "confirm_side_effects",
        },
    ).json()
    aid = agent["id"]
    for t in (appt_tool, ord_tool, slow_tool):
        assert c.post(f"/api/v1/agents/{aid}/tools", headers=ah, json={"tool_id": t["id"]}).status_code == 201
    sid = c.post("/api/v1/sessions", headers=ah, json={"agent_id": aid}).json()["id"]

    # Scenario C + D: Create pending -> Reject -> 0 mock bookings
    r_rej = c.post(
        f"/api/v1/sessions/{sid}/chat",
        headers=ah,
        json={"message": "Book appointment for Yash Goel on 2026-12-28 at 14:00"},
    ).json()
    pid_rej = r_rej["pending_confirmations"][0]["execution_id"]
    assert httpx.get(f"{base_url}/records").json()["appointments"] == []
    rej_resp = c.post(f"/api/v1/tool-executions/{pid_rej}/reject", headers=ah, json={"reason": "No thanks"})
    assert rej_resp.status_code == 200
    assert rej_resp.json()["status"] == "rejected"
    assert httpx.get(f"{base_url}/records").json()["appointments"] == []

    # Scenario C + E + F: Pending -> Confirm -> 1 mock booking -> Duplicate Confirm -> 409 & still 1 booking
    r_ok = c.post(
        f"/api/v1/sessions/{sid}/chat",
        headers=ah,
        json={"message": "Book appointment for Yash Goel on 2026-12-28 at 14:00"},
    ).json()
    pending_ok = r_ok["pending_confirmations"][0]
    pid_ok = pending_ok["execution_id"]
    # Other user Bob cannot confirm Alice's execution
    assert c.post(f"/api/v1/tool-executions/{pid_ok}/confirm", headers=bh, json={}).status_code == 404
    conf_resp = c.post(
        f"/api/v1/tool-executions/{pid_ok}/confirm",
        headers=ah,
        json={"expected_arguments_hash": pending_ok["arguments_hash"]},
    )
    assert conf_resp.status_code == 200
    assert conf_resp.json()["status"] == "succeeded"
    assert conf_resp.json()["result"]["data"]["booking_id"] == "NR-BK-1001"
    assert len(httpx.get(f"{base_url}/records").json()["appointments"]) == 1
    # Replay confirm rejected cleanly with zero duplicate booking
    assert c.post(f"/api/v1/tool-executions/{pid_ok}/confirm", headers=ah, json={}).status_code == 409
    assert len(httpx.get(f"{base_url}/records").json()["appointments"]) == 1

    # Scenario G: Expired confirmation rejected cleanly
    r_exp = c.post(
        f"/api/v1/sessions/{sid}/chat",
        headers=ah,
        json={"message": "Book appointment for Yash Goel on 2026-12-28 at 14:00"},
    ).json()
    pid_exp = r_exp["pending_confirmations"][0]["execution_id"]
    with sf() as db:
        db.execute(
            update(ToolExecution)
            .where(ToolExecution.id == UUID(pid_exp))
            .values(confirmation_expires_at=utc_now() - timedelta(minutes=10))
        )
        db.commit()
    exp_resp = c.post(f"/api/v1/tool-executions/{pid_exp}/confirm", headers=ah, json={})
    assert exp_resp.status_code == 409
    assert len(httpx.get(f"{base_url}/records").json()["appointments"]) == 1

    # Scenario H: Missing/Unknown order fails safely
    r_404 = c.post(f"/api/v1/sessions/{sid}/chat", headers=ah, json={"message": "Look up order NR-9999"}).json()
    assert r_404["tool_executions"][0]["status"] == "failed"

    # Scenario I: Side-effect timeout records unknown_outcome without retrying or booking
    r_slow = c.post(f"/api/v1/sessions/{sid}/chat", headers=ah, json={"message": "Run slow booking now"}).json()
    pid_slow = r_slow["pending_confirmations"][0]["execution_id"]
    slow_conf = c.post(f"/api/v1/tool-executions/{pid_slow}/confirm", headers=ah, json={})
    assert slow_conf.status_code == 200
    assert slow_conf.json()["status"] == "unknown_outcome"
    assert len(httpx.get(f"{base_url}/records").json()["appointments"]) == 1

    # Scenario J: Changed permissions (detach tool) blocks confirmation cleanly
    r_rev = c.post(
        f"/api/v1/sessions/{sid}/chat",
        headers=ah,
        json={"message": "Book appointment for Yash Goel on 2026-12-28 at 14:00"},
    ).json()
    pid_rev = r_rev["pending_confirmations"][0]["execution_id"]
    assert c.delete(f"/api/v1/agents/{aid}/tools/{appt_tool['id']}", headers=ah).status_code == 204
    rev_conf = c.post(f"/api/v1/tool-executions/{pid_rev}/confirm", headers=ah, json={})
    assert rev_conf.status_code == 200
    assert rev_conf.json()["status"] == "rejected"
    assert len(httpx.get(f"{base_url}/records").json()["appointments"]) == 1
    assert json.loads(json.dumps(rev_conf.json()["error_message"])).lower().find("revoked") >= 0
