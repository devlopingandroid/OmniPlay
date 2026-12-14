"""Phase 5.6 tests for builtin tool execution, AST math safety, policies, and confirmation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.models.base import utc_now
from backend.models.tool import Tool
from backend.models.tool_execution import ToolExecution
from backend.services.ingestion_manager import IngestionManager
from backend.services.knowledge_cache import reset_shared_knowledge_cache
from backend.services.model_manager import ModelManager, get_model_manager
from backend.services.tool_registry import (
    BuiltinExecutionContext,
    BuiltinToolError,
    execute_builtin_tool,
)
from tests.conftest import authenticate_client, upgrade_temp_db
from tests.test_vector_search import _TopicSentenceTransformer


def _wait_ready(client: TestClient, doc_id: str, headers: dict[str, str]) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/documents/{doc_id}/status", headers=headers)
        assert res.status_code == 200
        st = res.json()["status"]
        if st == "ready":
            return
        if st == "failed":
            raise AssertionError(f"Ingestion failed: {res.json()}")
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for document ingestion")


@pytest.fixture()
def exec_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated environment with temp SQLite DB, fake topic embedder, IngestionManager, and ModelManager."""
    import sentence_transformers

    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        lambda mid, **kw: _TopicSentenceTransformer(mid, **kw),
    )
    reset_shared_knowledge_cache()

    db_file = tmp_path / "exec.db"
    database_url = f"sqlite:///{db_file}"
    upgrade_temp_db(database_url)

    settings = Settings(
        DATABASE_URL=database_url,
        RATE_LIMIT_ENABLED=False,
        JWT_SECRET_KEY="e" * 48,
        CREDENTIAL_ENCRYPTION_KEY=Fernet.generate_key().decode("ascii"),
        KNOWLEDGE_STORAGE_DIR=str(tmp_path / "kb"),
        KNOWLEDGE_AUTO_PROCESS_ON_UPLOAD=True,
        KNOWLEDGE_CHUNK_TARGET_TOKENS=40,
        KNOWLEDGE_CHUNK_OVERLAP_TOKENS=8,
        KNOWLEDGE_CHUNK_MAX_TOKENS=60,
        EMBEDDING_BATCH_SIZE=4,
    )
    engine = create_db_engine(database_url)
    sf = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    manager = ModelManager(settings)
    ing_mgr = IngestionManager(db_bind=engine, settings=settings, model_manager=manager)
    ing_mgr.start()

    def _override_db():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_model_manager] = lambda: manager

    try:
        with TestClient(app) as client:
            app.state.model_manager = manager
            app.state.ingestion_manager = ing_mgr
            alice = authenticate_client(
                client,
                sf,
                email="exec_alice@example.com",
                display_name="Alice",
                password="Password123!",
                attach_to_client=False,
                settings=settings,
            )
            yield {
                "client": client,
                "sf": sf,
                "settings": settings,
                "manager": manager,
                "alice": alice,
            }
    finally:
        reset_shared_knowledge_cache()
        ing_mgr.shutdown(timeout=3.0)
        manager.shutdown()
        app.dependency_overrides.clear()
        engine.dispose()


def test_builtin_calculate_datetime_units_and_demo_slots(exec_env) -> None:
    """Builtin handlers execute safely via AST/ZoneInfo and block code injection."""
    sf = exec_env["sf"]
    settings = exec_env["settings"]
    manager = exec_env["manager"]
    owner_id = exec_env["alice"]["user"].id

    with sf() as db:
        ctx = BuiltinExecutionContext(
            db=db,
            owner_id=owner_id,
            agent_id=uuid4(),
            model_manager=manager,
            settings=settings,
        )
        res = execute_builtin_tool("calculate", {"expression": "(150 * 0.18) + 25"}, ctx)
        assert res["result"] == 52

        dt = execute_builtin_tool("get_current_datetime", {"timezone": "Asia/Kolkata"}, ctx)
        assert dt["timezone"] == "Asia/Kolkata"
        assert "+05:30" in dt["iso_datetime"]

        conv = execute_builtin_tool(
            "convert_units", {"value": 100, "from_unit": "c", "to_unit": "f"}, ctx
        )
        assert conv["result"] == 212.0

        slots = execute_builtin_tool(
            "demo_check_appointment_slots",
            {"date": "2026-12-14", "service_type": "onboarding"},
            ctx,
        )
        assert slots["synthetic_demo"] is True
        assert "11:00" in slots["available_slots_local"]

        # Safety blocks on eval/import/power/div0
        for bad_expr in ("__import__('os').system('echo 1')", "10 / 0", "2 ** 500"):
            with pytest.raises(BuiltinToolError):
                execute_builtin_tool("calculate", {"expression": bad_expr}, ctx)

        with pytest.raises(BuiltinToolError):
            execute_builtin_tool("get_current_datetime", {"timezone": "Mars/Phobos"}, ctx)


def test_search_knowledge_base_builtin_respects_agent_kb_scope(exec_env) -> None:
    """Built-in search_knowledge_base only searches active KBs attached to that agent."""
    client: TestClient = exec_env["client"]
    ah = exec_env["alice"]["headers"]
    sf = exec_env["sf"]
    settings = exec_env["settings"]
    manager = exec_env["manager"]
    owner_id = exec_env["alice"]["user"].id

    # Create two agents and two KBs with ready chunks; attach KB1 only to agent1
    kb1 = client.post("/api/v1/knowledge-bases", headers=ah, json={"name": "KB One"}).json()["id"]
    kb2 = client.post("/api/v1/knowledge-bases", headers=ah, json={"name": "KB Two"}).json()["id"]

    # Ingest one document into each KB through real upload + ingestion worker
    up1 = client.post(
        f"/api/v1/knowledge-bases/{kb1}/documents",
        files={"file": ("policy.txt", b"Standard refund period is 17 days after delivery.", "text/plain")},
        headers=ah,
    ).json()
    _wait_ready(client, up1["id"], ah)

    up2 = client.post(
        f"/api/v1/knowledge-bases/{kb2}/documents",
        files={"file": ("secret_kb2.txt", b"Secret internal support fee code is NORTH99.", "text/plain")},
        headers=ah,
    ).json()
    _wait_ready(client, up2["id"], ah)

    ag1 = client.post(
        "/api/v1/agents",
        headers=ah,
        json={"name": "Agent 1", "system_prompt": "Helpful.", "tools_enabled": True},
    ).json()["id"]
    assert (
        client.post(f"/api/v1/agents/{ag1}/knowledge-bases", headers=ah, json={"knowledge_base_id": kb1}).status_code
        == 201
    )

    from uuid import UUID

    with sf() as db:
        ctx = BuiltinExecutionContext(
            db=db,
            owner_id=owner_id,
            agent_id=UUID(ag1),
            model_manager=manager,
            settings=settings,
        )
        hit = execute_builtin_tool("search_knowledge_base", {"query": "refund delivery days", "top_k": 3}, ctx)
        assert hit["match_count"] >= 1
        assert "17 days" in hit["matches"][0]["text"]

        # Unattached KB2 content must NOT leak into agent1's KB search
        unattached = execute_builtin_tool("search_knowledge_base", {"query": "NORTH99 discount code", "top_k": 3}, ctx)
        joined = " ".join(m["text"] for m in unattached["matches"])
        assert "NORTH99" not in joined


def test_confirmation_lifecycle_replay_expiry_hash_mismatch_and_concurrency(exec_env) -> None:
    """Single-use atomic confirmation blocks replay, argument tampering, expiry, and parallel races."""
    client: TestClient = exec_env["client"]
    ah = exec_env["alice"]["headers"]
    sf = exec_env["sf"]
    manager = exec_env["manager"]
    owner_id = exec_env["alice"]["user"].id

    # Create agent with tools_enabled & confirm_all policy (forces even read_only tool through confirmation!)
    agent_id = client.post(
        "/api/v1/agents",
        headers=ah,
        json={
            "name": "Confirm Agent",
            "system_prompt": "Strict.",
            "tools_enabled": True,
            "tool_execution_policy": "confirm_all",
        },
    ).json()["id"]

    tool_id = client.post(
        "/api/v1/tools",
        headers=ah,
        json={
            "name": "calc_strict",
            "display_name": "Strict Calc",
            "description": "Compute math.",
            "tool_type": "builtin",
            "risk_classification": "read_only",
            "parameters_schema": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
                "additionalProperties": False,
            },
            "execution_config": {"handler_name": "calculate"},
        },
    ).json()["id"]
    assert client.post(f"/api/v1/agents/{agent_id}/tools", headers=ah, json={"tool_id": tool_id}).status_code == 201

    from uuid import UUID
    from backend.services.tool_executor import run_tool_invocation

    with sf() as db:
        out = run_tool_invocation(
            db=db,
            owner_id=owner_id,
            agent_id=UUID(agent_id),
            session_id=None,
            turn_id="turn_c1",
            tool_call_id="call_c1",
            tool_name="calc_strict",
            raw_arguments={"expression": "6 * 7"},
            tool_execution_policy="confirm_all",
            model_manager=manager,
            settings=exec_env["settings"],
        )
        assert out.confirmation_required is True
        exec_id = str(out.execution.id)
        arg_hash = out.execution.arguments_hash

    # Hash mismatch rejected
    mismatch = client.post(
        f"/api/v1/tool-executions/{exec_id}/confirm",
        headers=ah,
        json={"expected_arguments_hash": "0" * 64},
    )
    assert mismatch.status_code == 409

    # Concurrent double-confirm race: exactly one succeeds (200), others fail with 409 Conflict
    def _try_confirm():
        return client.post(
            f"/api/v1/tool-executions/{exec_id}/confirm",
            headers=ah,
            json={"expected_arguments_hash": arg_hash},
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_try_confirm) for _ in range(4)]
        responses = [f.result() for f in futures]

    codes = sorted(r.status_code for r in responses)
    assert codes.count(200) == 1
    assert codes.count(409) == 3
    winner = next(r for r in responses if r.status_code == 200).json()
    assert winner["status"] == "succeeded"
    assert winner["result"]["result"] == 42

    # Replay after completion rejected (409)
    assert client.post(f"/api/v1/tool-executions/{exec_id}/confirm", headers=ah, json={}).status_code == 409

    # Reject flow & Expiry flow
    with sf() as db:
        out2 = run_tool_invocation(
            db=db,
            owner_id=owner_id,
            agent_id=UUID(agent_id),
            session_id=None,
            turn_id="turn_c2",
            tool_call_id="call_c2",
            tool_name="calc_strict",
            raw_arguments={"expression": "10 + 5"},
            tool_execution_policy="confirm_all",
            model_manager=manager,
            settings=exec_env["settings"],
        )
        exec_id2 = str(out2.execution.id)

        out3 = run_tool_invocation(
            db=db,
            owner_id=owner_id,
            agent_id=UUID(agent_id),
            session_id=None,
            turn_id="turn_c3",
            tool_call_id="call_c3",
            tool_name="calc_strict",
            raw_arguments={"expression": "20 + 5"},
            tool_execution_policy="confirm_all",
            model_manager=manager,
            settings=exec_env["settings"],
        )
        exec_id3 = str(out3.execution.id)
        row3 = db.get(ToolExecution, UUID(exec_id3))
        assert row3 is not None
        row3.confirmation_expires_at = utc_now() - timedelta(seconds=10)
        db.commit()

    rej = client.post(
        f"/api/v1/tool-executions/{exec_id2}/reject",
        headers=ah,
        json={"reason": "User cancelled"},
    )
    assert rej.status_code == 200
    assert rej.json()["status"] == "rejected"
    assert client.post(f"/api/v1/tool-executions/{exec_id2}/confirm", headers=ah, json={}).status_code == 409

    exp_resp = client.post(f"/api/v1/tool-executions/{exec_id3}/confirm", headers=ah, json={})
    assert exp_resp.status_code == 409
    assert client.get(f"/api/v1/tool-executions/{exec_id3}", headers=ah).json()["status"] == "expired"
    _ = SimpleNamespace, Tool
