"""Phase 5.6 tests for tool management CRUD, builtin catalogue, agent attachment, and API scopes."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.core.security import hash_password
from backend.main import app
from backend.models.tool_execution import ToolExecution
from backend.models.user import User
from backend.services.model_manager import ModelManager, get_model_manager
from tests.conftest import authenticate_client, upgrade_temp_db


@pytest.fixture()
def tools_env(tmp_path: Path):
    """Isolated FastAPI app configured for tool, credential, and agent CRUD tests."""
    db_file = tmp_path / "tools.db"
    database_url = f"sqlite:///{db_file}"
    upgrade_temp_db(database_url)

    fernet_key = Fernet.generate_key().decode("ascii")
    settings = Settings(
        DATABASE_URL=database_url,
        RATE_LIMIT_ENABLED=False,
        JWT_SECRET_KEY="t" * 48,
        CREDENTIAL_ENCRYPTION_KEY=fernet_key,
        HTTP_TOOLS_REQUIRE_HTTPS=True,
        HTTP_TOOLS_ALLOW_HOSTS=["api.example.com"],
        HTTP_TOOLS_ALLOWED_PORTS=[443],
    )
    engine = create_db_engine(database_url)
    session_factory = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    manager = ModelManager(settings)

    def _override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_model_manager] = lambda: manager

    with TestClient(app) as client:
        alice = authenticate_client(
            client,
            session_factory,
            email="alice@example.com",
            display_name="Alice",
            password="Password123!",
            attach_to_client=False,
            settings=settings,
        )
        bob = authenticate_client(
            client,
            session_factory,
            email="bob@example.com",
            display_name="Bob",
            password="Password123!",
            attach_to_client=False,
            settings=settings,
        )
        yield {
            "client": client,
            "session_factory": session_factory,
            "settings": settings,
            "alice": alice,
            "bob": bob,
        }

    app.dependency_overrides.clear()
    engine.dispose()


def _calc_tool_payload(name: str = "calc_math") -> dict:
    return {
        "name": name,
        "display_name": "Calculator",
        "description": "Safely evaluate basic arithmetic.",
        "tool_type": "builtin",
        "risk_classification": "read_only",
        "parameters_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "minLength": 1, "maxLength": 100},
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        "execution_config": {"handler_name": "calculate"},
        "timeout_seconds": 5.0,
    }


def test_builtin_catalogue_and_tool_crud_validation(tools_env) -> None:
    """Built-ins list cleanly and invalid schemas/configs/duplicates are rejected."""
    client: TestClient = tools_env["client"]
    ah = tools_env["alice"]["headers"]

    builtins_resp = client.get("/api/v1/tools/builtins", headers=ah)
    assert builtins_resp.status_code == 200
    handlers = {item["handler_name"] for item in builtins_resp.json()}
    assert {
        "get_current_datetime",
        "calculate",
        "convert_units",
        "search_knowledge_base",
        "demo_check_appointment_slots",
    }.issubset(handlers)

    # Create valid builtin tool
    create_resp = client.post("/api/v1/tools", headers=ah, json=_calc_tool_payload("calc_math"))
    assert create_resp.status_code == 201, create_resp.text
    tool_id = create_resp.json()["id"]
    assert create_resp.json()["requires_confirmation"] is False

    # Duplicate callable name within same owner rejected
    dup_resp = client.post("/api/v1/tools", headers=ah, json=_calc_tool_payload("calc_math"))
    assert dup_resp.status_code == 409

    # Same name for another owner succeeds (per-owner uniqueness)
    bob_resp = client.post(
        "/api/v1/tools",
        headers=tools_env["bob"]["headers"],
        json=_calc_tool_payload("calc_math"),
    )
    assert bob_resp.status_code == 201

    # Code-injection key rejected
    bad_code_payload = _calc_tool_payload("bad_code")
    bad_code_payload["execution_config"] = {"handler_name": "calculate", "python": "import os"}
    assert client.post("/api/v1/tools", headers=ah, json=bad_code_payload).status_code == 422

    # Unknown builtin handler rejected
    bad_handler = _calc_tool_payload("bad_handler")
    bad_handler["execution_config"] = {"handler_name": "os_system"}
    assert client.post("/api/v1/tools", headers=ah, json=bad_handler).status_code == 422

    # Remote $ref JSON Schema rejected
    bad_schema = _calc_tool_payload("bad_ref")
    bad_schema["parameters_schema"] = {
        "type": "object",
        "properties": {"x": {"$ref": "http://evil.example/schema.json"}},
        "additionalProperties": False,
    }
    assert client.post("/api/v1/tools", headers=ah, json=bad_schema).status_code == 422

    # Read and update
    get_resp = client.get(f"/api/v1/tools/{tool_id}", headers=ah)
    assert get_resp.status_code == 200
    patch_resp = client.patch(
        f"/api/v1/tools/{tool_id}",
        headers=ah,
        json={"display_name": "Updated Calc", "timeout_seconds": 8.0},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["display_name"] == "Updated Calc"

    # Hard delete succeeds when no executions exist
    del_resp = client.delete(f"/api/v1/tools/{tool_id}", headers=ah)
    assert del_resp.status_code == 204
    assert client.get(f"/api/v1/tools/{tool_id}", headers=ah).status_code == 404


def test_tool_soft_deactivation_preserves_execution_history_and_agent_links(tools_env) -> None:
    """Tools with execution history deactivate softly and cross-user/inactive links fail."""
    client: TestClient = tools_env["client"]
    ah = tools_env["alice"]["headers"]
    bh = tools_env["bob"]["headers"]
    sf = tools_env["session_factory"]

    agent_resp = client.post(
        "/api/v1/agents",
        headers=ah,
        json={"name": "Tool Agent", "system_prompt": "Helpful agent.", "tools_enabled": True},
    )
    assert agent_resp.status_code == 201
    agent_id = agent_resp.json()["id"]

    tool_resp = client.post("/api/v1/tools", headers=ah, json=_calc_tool_payload("agent_calc"))
    assert tool_resp.status_code == 201
    tool_id = tool_resp.json()["id"]

    # Attach tool to agent
    attach = client.post(
        f"/api/v1/agents/{agent_id}/tools",
        headers=ah,
        json={"tool_id": tool_id},
    )
    assert attach.status_code == 201

    # Duplicate attachment rejected
    assert (
        client.post(
            f"/api/v1/agents/{agent_id}/tools",
            headers=ah,
            json={"tool_id": tool_id},
        ).status_code
        == 409
    )

    # Bob cannot attach Alice's tool or touch Alice's agent
    assert (
        client.post(
            f"/api/v1/agents/{agent_id}/tools",
            headers=bh,
            json={"tool_id": tool_id},
        ).status_code
        == 404
    )
    bob_agent = client.post(
        "/api/v1/agents",
        headers=bh,
        json={"name": "Bob Agent", "system_prompt": "Bob prompt."},
    ).json()["id"]
    assert (
        client.post(
            f"/api/v1/agents/{bob_agent}/tools",
            headers=bh,
            json={"tool_id": tool_id},
        ).status_code
        == 404
    )

    # Insert an execution row referencing the tool -> DELETE must soft-deactivate instead of hard delete
    import json

    with sf() as db:
        owner_row = db.query(User).filter(User.email == "alice@example.com").one()
        exec_row = ToolExecution(
            owner_id=owner_row.id,
            agent_id=UUID(agent_id),
            tool_id=UUID(tool_id),
            tool_name="agent_calc",
            tool_call_id="call_hist_1",
            arguments_json=json.dumps({"expression": "2+2"}),
            arguments_hash="h" * 64,
            status="succeeded",
            confirmation_status="not_required",
            result_json=json.dumps({"result": 4}),
        )
        db.add(exec_row)
        db.commit()

    del_resp = client.delete(f"/api/v1/tools/{tool_id}", headers=ah)
    assert del_resp.status_code == 204

    still_there = client.get(f"/api/v1/tools/{tool_id}", headers=ah)
    assert still_there.status_code == 200
    assert still_there.json()["is_active"] is False

    # Detach and verify deactivated tool cannot be re-attached
    assert (
        client.delete(f"/api/v1/agents/{agent_id}/tools/{tool_id}", headers=ah).status_code
        == 204
    )
    assert (
        client.post(
            f"/api/v1/agents/{agent_id}/tools",
            headers=ah,
            json={"tool_id": tool_id},
        ).status_code
        == 422
    )


def test_tool_and_credential_api_key_scopes(tools_env) -> None:
    """API keys require explicit tools:* scopes and are rejected from JWT-only credentials."""
    client: TestClient = tools_env["client"]
    ah = tools_env["alice"]["headers"]

    narrow_key = client.post(
        "/api/v1/api-keys",
        headers=ah,
        json={"name": "read-agents-only", "scopes": ["agents:read"]},
    ).json()["api_key"]
    tools_rw_key = client.post(
        "/api/v1/api-keys",
        headers=ah,
        json={"name": "tools-rw", "scopes": ["tools:read", "tools:write"]},
    ).json()["api_key"]

    assert client.get("/api/v1/tools", headers={"X-API-Key": narrow_key}).status_code == 403
    assert (
        client.post(
            "/api/v1/tools",
            headers={"X-API-Key": narrow_key},
            json=_calc_tool_payload("k_fail"),
        ).status_code
        == 403
    )

    assert client.get("/api/v1/tools", headers={"X-API-Key": tools_rw_key}).status_code == 200
    assert (
        client.post(
            "/api/v1/tools",
            headers={"X-API-Key": tools_rw_key},
            json=_calc_tool_payload("k_ok"),
        ).status_code
        == 201
    )

    # Credentials management rejects API keys completely (even with tools scopes)
    assert (
        client.get("/api/v1/credentials", headers={"X-API-Key": tools_rw_key}).status_code
        == 403
    )
    assert client.get("/api/v1/credentials", headers=ah).status_code == 200
    _ = hash_password, uuid4
