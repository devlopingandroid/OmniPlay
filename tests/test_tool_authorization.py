"""Phase 5.6/5.7 authorization tests: cross-user isolation, revoked permissions, and session binding."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.services.model_manager import ModelManager, get_model_manager
from backend.services.tool_executor import run_tool_invocation
from tests.conftest import authenticate_client, upgrade_temp_db


@pytest.fixture()
def authz_tools_env(tmp_path: Path):
    """Isolated multi-user app for cross-user tool/credential/confirmation authorization checks."""
    db_file = tmp_path / "authz_tools.db"
    database_url = f"sqlite:///{db_file}"
    upgrade_temp_db(database_url)

    settings = Settings(
        DATABASE_URL=database_url,
        RATE_LIMIT_ENABLED=False,
        JWT_SECRET_KEY="z" * 48,
        CREDENTIAL_ENCRYPTION_KEY=Fernet.generate_key().decode("ascii"),
        HTTP_TOOLS_ALLOW_HOSTS=["api.example.com"],
    )
    engine = create_db_engine(database_url)
    sf = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    manager = ModelManager(settings)

    def _override_db():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_model_manager] = lambda: manager

    with TestClient(app) as client:
        alice = authenticate_client(
            client,
            sf,
            email="alice_t@example.com",
            display_name="Alice",
            password="Password123!",
            attach_to_client=False,
            settings=settings,
        )
        bob = authenticate_client(
            client,
            sf,
            email="bob_t@example.com",
            display_name="Bob",
            password="Password123!",
            attach_to_client=False,
            settings=settings,
        )
        yield {"client": client, "sf": sf, "settings": settings, "manager": manager, "alice": alice, "bob": bob}

    app.dependency_overrides.clear()
    engine.dispose()


def test_cross_user_isolation_and_live_permission_revocation(authz_tools_env) -> None:
    """Bob cannot inspect/confirm Alice's resources, and revoked tool auth blocks pending execution."""
    client: TestClient = authz_tools_env["client"]
    ah = authz_tools_env["alice"]["headers"]
    bh = authz_tools_env["bob"]["headers"]
    sf = authz_tools_env["sf"]
    manager = authz_tools_env["manager"]
    settings = authz_tools_env["settings"]

    # Alice creates credential, tool, agent, and session
    cred_id = client.post(
        "/api/v1/credentials",
        headers=ah,
        json={"name": "alice-cred", "credential_type": "bearer", "secret": "sec-token-123"},
    ).json()["id"]

    tool_id = client.post(
        "/api/v1/tools",
        headers=ah,
        json={
            "name": "alice_calc",
            "display_name": "Alice Calc",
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

    agent_id = client.post(
        "/api/v1/agents",
        headers=ah,
        json={
            "name": "Alice Tool Agent",
            "system_prompt": "Helpful.",
            "tools_enabled": True,
            "tool_execution_policy": "confirm_all",
        },
    ).json()["id"]

    assert client.post(f"/api/v1/agents/{agent_id}/tools", headers=ah, json={"tool_id": tool_id}).status_code == 201
    sess_id = client.post("/api/v1/sessions", headers=ah, json={"agent_id": agent_id}).json()["id"]

    # Create pending execution for Alice
    with sf() as db:
        out = run_tool_invocation(
            db=db,
            owner_id=authz_tools_env["alice"]["user"].id,
            agent_id=UUID(agent_id),
            session_id=UUID(sess_id),
            turn_id="turn_a1",
            tool_call_id="call_a1",
            tool_name="alice_calc",
            raw_arguments={"expression": "3 * 9"},
            tool_execution_policy="confirm_all",
            model_manager=manager,
            settings=settings,
        )
        exec_id = str(out.execution.id)
        arg_hash = out.execution.arguments_hash

    # Bob is completely blocked from Alice's credential, tool, session executions, and confirmations
    assert client.get(f"/api/v1/credentials/{cred_id}", headers=bh).status_code == 404
    assert client.delete(f"/api/v1/credentials/{cred_id}", headers=bh).status_code == 404
    assert client.get(f"/api/v1/tools/{tool_id}", headers=bh).status_code == 404
    assert client.patch(f"/api/v1/tools/{tool_id}", headers=bh, json={"display_name": "Pwn"}).status_code == 404
    assert client.get(f"/api/v1/agents/{agent_id}/tools", headers=bh).status_code == 404
    assert client.get(f"/api/v1/sessions/{sess_id}/tool-executions", headers=bh).status_code == 404
    assert client.get(f"/api/v1/tool-executions/{exec_id}", headers=bh).status_code == 404
    assert client.post(f"/api/v1/tool-executions/{exec_id}/confirm", headers=bh, json={"expected_arguments_hash": arg_hash}).status_code == 404
    assert client.post(f"/api/v1/tool-executions/{exec_id}/reject", headers=bh, json={}).status_code == 404

    # Alice detaches the tool BEFORE confirming -> live authorization check at confirmation must reject!
    assert client.delete(f"/api/v1/agents/{agent_id}/tools/{tool_id}", headers=ah).status_code == 204
    revoked_confirm = client.post(
        f"/api/v1/tool-executions/{exec_id}/confirm",
        headers=ah,
        json={"expected_arguments_hash": arg_hash},
    )
    assert revoked_confirm.status_code == 200
    assert revoked_confirm.json()["status"] == "rejected"
    assert "revoked" in (revoked_confirm.json()["error_message"] or "").lower()
