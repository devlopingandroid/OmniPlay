"""Authorization, scope enforcement, IDOR isolation, and WS ticket security tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker
from starlette.websockets import WebSocketDisconnect

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.models import Agent
from backend.services.model_manager import ModelManager, get_model_manager
from tests.conftest import authenticate_client, upgrade_temp_db
from tests.test_conversation import MemoryAwareMockLLM, MockSTT, MockTTS
from tests.test_websocket import ScriptedVADProvider


@pytest.fixture()
def authz_env(tmp_path: Path):
    """Provide two isolated users, mocked inference, and TestClient."""
    db_file = tmp_path / "test_authz.db"
    db_url = f"sqlite:///{db_file}"
    upgrade_temp_db(db_url)

    engine = create_db_engine(db_url)
    session_factory = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )

    test_settings = Settings(
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="q7W2eR9tY4uI1oP6aS3dF8gH5jK0lZ2xC7vB4nM9kL",
        PUBLIC_REGISTRATION_ENABLED=False,
        COOKIE_SECURE=False,
        RATE_LIMIT_ENABLED=False,
        WS_INACTIVITY_TIMEOUT_SECONDS=2.0,
    )
    manager = ModelManager(test_settings)
    manager._stt = MockSTT()  # type: ignore[assignment]
    manager._stt_state = "ready"
    manager._tts = MockTTS()  # type: ignore[assignment]
    manager._tts_state = "ready"
    manager._llm = MemoryAwareMockLLM()  # type: ignore[assignment]
    manager._vad = ScriptedVADProvider()  # type: ignore[assignment]
    manager._vad_state = "ready"

    def override_get_db():
        db = session_factory()
        try:
            yield db
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_model_manager] = lambda: manager

    try:
        with TestClient(app) as client:
            app.state.model_manager = manager
            alice = authenticate_client(
                client,
                session_factory,
                email="alice@example.com",
                display_name="Alice",
                attach_to_client=False,
                settings=test_settings,
            )
            bob = authenticate_client(
                client,
                session_factory,
                email="bob@example.com",
                display_name="Bob",
                attach_to_client=False,
                settings=test_settings,
            )
            yield {
                "client": client,
                "session_factory": session_factory,
                "settings": test_settings,
                "alice": alice,
                "bob": bob,
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_unauthenticated_endpoints_rejected_while_liveness_stays_public(authz_env) -> None:
    """All sensitive REST endpoints require auth; minimal /health remains public."""
    client: TestClient = authz_env["client"]
    fake_id = str(uuid.uuid4())

    assert client.get("/").status_code == 200
    assert client.get("/api/v1/health").status_code == 200

    protected = [
        ("GET", "/api/v1/health/ready"),
        ("GET", "/api/v1/health/models"),
        ("GET", "/api/v1/models"),
        ("GET", "/api/v1/auth/me"),
        ("GET", "/api/v1/api-keys"),
        ("GET", "/api/v1/agents"),
        ("POST", "/api/v1/agents"),
        ("GET", f"/api/v1/agents/{fake_id}"),
        ("PATCH", f"/api/v1/agents/{fake_id}"),
        ("DELETE", f"/api/v1/agents/{fake_id}"),
        ("GET", "/api/v1/sessions"),
        ("POST", "/api/v1/sessions"),
        ("GET", f"/api/v1/sessions/{fake_id}"),
        ("GET", f"/api/v1/sessions/{fake_id}/messages"),
        ("POST", f"/api/v1/sessions/{fake_id}/end"),
        ("POST", f"/api/v1/sessions/{fake_id}/token"),
        ("POST", f"/api/v1/sessions/{fake_id}/chat"),
        ("POST", f"/api/v1/sessions/{fake_id}/chat/stream"),
        ("POST", "/api/v1/chat"),
        ("POST", "/api/v1/chat/stream"),
        ("POST", "/api/v1/tts"),
    ]
    for method, url in protected:
        resp = client.request(method, url)
        assert resp.status_code == 401, f"{method} {url} returned {resp.status_code}"


def test_cross_user_idor_and_legacy_agent_isolation(authz_env) -> None:
    """User B cannot read/modify/infer on User A's agents/sessions or unowned legacy agents."""
    client: TestClient = authz_env["client"]
    alice_h = authz_env["alice"]["headers"]
    bob_h = authz_env["bob"]["headers"]

    # Insert unowned legacy agent directly into DB
    with authz_env["session_factory"]() as db:
        legacy = Agent(name="Unowned Legacy", system_prompt="Legacy.", owner_id=None)
        db.add(legacy)
        db.commit()
        legacy_id = str(legacy.id)

    # Alice creates agent & session
    a_agent = client.post(
        "/api/v1/agents",
        headers=alice_h,
        json={"name": "Alice Agent", "system_prompt": "Alice secret prompt."},
    )
    assert a_agent.status_code == 201
    agent_id = a_agent.json()["id"]

    a_sess = client.post(
        "/api/v1/sessions",
        headers=alice_h,
        json={"agent_id": agent_id},
    )
    assert a_sess.status_code == 201
    sess_id = a_sess.json()["id"]

    # Neither Alice nor Bob sees unowned legacy agent
    assert client.get(f"/api/v1/agents/{legacy_id}", headers=alice_h).status_code == 404
    assert client.get(f"/api/v1/agents/{legacy_id}", headers=bob_h).status_code == 404

    # Bob sees zero agents and zero sessions
    assert client.get("/api/v1/agents", headers=bob_h).json()["total"] == 0
    assert client.get("/api/v1/sessions", headers=bob_h).json()["total"] == 0

    # Bob cannot access Alice's agent or session or inference endpoints
    assert client.get(f"/api/v1/agents/{agent_id}", headers=bob_h).status_code == 404
    assert (
        client.patch(
            f"/api/v1/agents/{agent_id}",
            headers=bob_h,
            json={"name": "Hijacked"},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/agents/{agent_id}", headers=bob_h).status_code == 404
    assert (
        client.post(
            "/api/v1/sessions",
            headers=bob_h,
            json={"agent_id": agent_id},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/chat",
            headers=bob_h,
            json={"agent_id": agent_id, "message": "Hello"},
        ).status_code
        == 404
    )
    assert client.get(f"/api/v1/sessions/{sess_id}", headers=bob_h).status_code == 404
    assert (
        client.get(f"/api/v1/sessions/{sess_id}/messages", headers=bob_h).status_code
        == 404
    )
    assert client.post(f"/api/v1/sessions/{sess_id}/end", headers=bob_h).status_code == 404
    assert client.post(f"/api/v1/sessions/{sess_id}/token", headers=bob_h).status_code == 404
    assert (
        client.post(
            f"/api/v1/sessions/{sess_id}/chat",
            headers=bob_h,
            json={"message": "Steal context"},
        ).status_code
        == 404
    )


def test_api_key_scope_enforcement(authz_env) -> None:
    """API keys only allow actions authorized by their granted scopes."""
    client: TestClient = authz_env["client"]
    alice_h = authz_env["alice"]["headers"]

    read_only_key = client.post(
        "/api/v1/api-keys",
        headers=alice_h,
        json={"name": "Read Only", "scopes": ["agents:read", "sessions:read"]},
    ).json()["api_key"]
    ro_h = {"Authorization": f"ApiKey {read_only_key}"}

    assert client.get("/api/v1/agents", headers=ro_h).status_code == 200
    assert (
        client.post(
            "/api/v1/agents",
            headers=ro_h,
            json={"name": "Denied", "system_prompt": "Denied"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/tts",
            headers=ro_h,
            json={"text": "Denied"},
        ).status_code
        == 403
    )


def test_voice_ticket_and_websocket_auth_guards(authz_env) -> None:
    """Voice tickets are single-use, session-bound, expiry-checked, and unusable on REST."""
    client: TestClient = authz_env["client"]
    alice_h = authz_env["alice"]["headers"]

    agent_id = client.post(
        "/api/v1/agents",
        headers=alice_h,
        json={"name": "WS Secure Agent", "system_prompt": "Be concise."},
    ).json()["id"]
    sess1 = client.post(
        "/api/v1/sessions",
        headers=alice_h,
        json={"agent_id": agent_id},
    ).json()["id"]
    sess2 = client.post(
        "/api/v1/sessions",
        headers=alice_h,
        json={"agent_id": agent_id},
    ).json()["id"]

    ticket1 = client.post(
        f"/api/v1/sessions/{sess1}/token",
        headers=alice_h,
    ).json()["ticket"]
    assert ticket1.startswith("omni_vt_")

    # Voice ticket cannot access REST APIs
    assert (
        client.get(
            "/api/v1/agents",
            headers={"Authorization": f"Bearer {ticket1}"},
        ).status_code
        == 401
    )

    # Ticket minted for sess1 cannot open sess2 WebSocket
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/voice/{sess2}") as ws_wrong:
            ws_wrong.send_json({"type": "auth", "ticket": ticket1})
            err = ws_wrong.receive_json()
            assert err["code"] == "unauthorized"
            ws_wrong.receive_json()

    # Binary audio frame sent before auth is rejected
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/voice/{sess1}") as ws_bin:
            ws_bin.send_bytes(b"\x00\x00" * 16)
            err = ws_bin.receive_json()
            assert err["code"] == "unauthorized"
            ws_bin.receive_json()

    # Valid ticket connects once, then replay fails
    with client.websocket_connect(f"/ws/voice/{sess1}") as ws_ok:
        ws_ok.send_json({"type": "auth", "ticket": ticket1})
        assert ws_ok.receive_json()["type"] == "ready"
        assert ws_ok.receive_json()["type"] == "listening"

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/voice/{sess1}") as ws_replay:
            ws_replay.send_json({"type": "auth", "ticket": ticket1})
            err = ws_replay.receive_json()
            assert err["code"] == "unauthorized"
            ws_replay.receive_json()

    # Expired voice ticket is rejected
    ticket_exp = client.post(
        f"/api/v1/sessions/{sess1}/token",
        headers=alice_h,
    ).json()["ticket"]
    tm = client.app.state.voice_ticket_manager  # type: ignore[attr-defined]
    digest = tm._digest(ticket_exp)
    tm._tickets[digest].claims = tm._tickets[digest].claims.__class__(
        user_id=tm._tickets[digest].claims.user_id,
        session_id=tm._tickets[digest].claims.session_id,
        agent_id=tm._tickets[digest].claims.agent_id,
        issued_at=datetime.now(UTC) - timedelta(minutes=2),
        expires_at=datetime.now(UTC) - timedelta(seconds=5),
    )
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/voice/{sess1}") as ws_exp:
            ws_exp.send_json({"type": "auth", "ticket": ticket_exp})
            err = ws_exp.receive_json()
            assert err["code"] == "unauthorized"
            ws_exp.receive_json()
