"""Automated tests for session lifecycle, history ordering, and snapshots."""

from datetime import datetime, timezone
from pathlib import Path
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session, sessionmaker

from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.models import Message
from backend.services.session_service import SessionLockManager
from tests.conftest import authenticate_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


@pytest.fixture()
def session_env(tmp_path: Path):
    """Provide isolated migrated SQLite DB and FastAPI TestClient."""
    db_file = tmp_path / "test_sessions.db"
    database_url = f"sqlite:///{db_file}"

    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")

    engine = create_db_engine(database_url)
    testing_session_local = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )

    def override_get_db():
        db = testing_session_local()
        try:
            yield db
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            authenticate_client(client, testing_session_local)
            yield {
                "client": client,
                "session_factory": testing_session_local,
                "engine": engine,
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _create_agent(client: TestClient, **overrides) -> dict:
    payload = {
        "name": "Session Test Agent",
        "system_prompt": "INITIAL_PROMPT: Be concise.",
        "llm_model": "qwen3:1.7b",
        "stt_model": "small",
        "tts_model": "hexgrad/Kokoro-82M",
        "voice": "af_heart",
        "language": "en",
        "temperature": 0.3,
        "max_tokens": 60,
        **overrides,
    }
    resp = client.post("/api/v1/agents", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_create_list_and_retrieve_sessions(session_env) -> None:
    """Verify session creation, validation, pagination, filtering, and retrieval."""
    client: TestClient = session_env["client"]

    agent1 = _create_agent(client, name="Agent 1")
    agent2 = _create_agent(client, name="Agent 2")
    inactive_agent = _create_agent(client, name="Inactive Agent", is_active=False)

    # Unknown and inactive agents rejected
    assert (
        client.post("/api/v1/sessions", json={"agent_id": str(uuid.uuid4())}).status_code
        == 404
    )
    assert (
        client.post("/api/v1/sessions", json={"agent_id": inactive_agent["id"]}).status_code
        == 422
    )
    # Non-active initial status rejected
    assert (
        client.post(
            "/api/v1/sessions",
            json={"agent_id": agent1["id"], "status": "completed"},
        ).status_code
        == 422
    )

    s1_resp = client.post("/api/v1/sessions", json={"agent_id": agent1["id"]})
    assert s1_resp.status_code == 201
    s1 = s1_resp.json()
    assert uuid.UUID(s1["id"])
    assert s1["agent_id"] == agent1["id"]
    assert s1["status"] == "active"
    assert s1["started_at"] is not None
    assert s1["ended_at"] is None
    assert s1["snapshot_llm_model"] == "qwen3:1.7b"
    assert s1["snapshot_voice"] == "af_heart"

    s2 = client.post("/api/v1/sessions", json={"agent_id": agent1["id"]}).json()
    s3 = client.post("/api/v1/sessions", json={"agent_id": agent2["id"]}).json()

    # End s2 so we can test status filtering
    end_resp = client.post(f"/api/v1/sessions/{s2['id']}/end", json={"status": "cancelled"})
    assert end_resp.status_code == 200
    assert end_resp.json()["status"] == "cancelled"
    assert end_resp.json()["ended_at"] is not None

    # List & pagination
    page1 = client.get("/api/v1/sessions?limit=2&offset=0").json()
    page2 = client.get("/api/v1/sessions?limit=2&offset=2").json()
    assert page1["total"] == 3
    assert len(page1["items"]) == 2
    assert len(page2["items"]) == 1
    assert {i["id"] for i in page1["items"]} | {i["id"] for i in page2["items"]} == {
        s1["id"],
        s2["id"],
        s3["id"],
    }

    # Filter by agent_id and status
    by_agent1 = client.get(f"/api/v1/sessions?agent_id={agent1['id']}").json()
    assert by_agent1["total"] == 2
    by_cancelled = client.get("/api/v1/sessions?status=cancelled").json()
    assert by_cancelled["total"] == 1
    assert by_cancelled["items"][0]["id"] == s2["id"]

    # Retrieve by UUID & 404/422
    get_resp = client.get(f"/api/v1/sessions/{s1['id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == s1["id"]
    assert client.get(f"/api/v1/sessions/{uuid.uuid4()}").status_code == 404
    assert client.get("/api/v1/sessions/bad-uuid").status_code == 422


def test_session_lifecycle_transitions_idempotency_and_ended_rejection(
    session_env,
) -> None:
    """Verify controlled state transitions, repeated ending, and ended turn rejection."""
    client: TestClient = session_env["client"]
    agent = _create_agent(client)
    session_id = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()["id"]

    # End as completed
    r1 = client.post(f"/api/v1/sessions/{session_id}/end", json={"status": "completed"})
    assert r1.status_code == 200
    assert r1.json()["status"] == "completed"
    ended_at_first = r1.json()["ended_at"]
    assert ended_at_first is not None

    # Repeated end with same status is idempotent and preserves ended_at
    r2 = client.post(f"/api/v1/sessions/{session_id}/end", json={"status": "completed"})
    assert r2.status_code == 200
    assert r2.json()["ended_at"] == ended_at_first

    # Conflicting terminal transition (completed -> cancelled) rejected with 422
    r_conflict = client.post(
        f"/api/v1/sessions/{session_id}/end",
        json={"status": "cancelled"},
    )
    assert r_conflict.status_code == 422

    # Invalid target status rejected with 422
    assert (
        client.post(f"/api/v1/sessions/{session_id}/end", json={"status": "active"}).status_code
        == 422
    )

    # Ended session cannot accept new chat, stream, or voice turns
    assert (
        client.post(
            f"/api/v1/sessions/{session_id}/chat",
            json={"message": "Still there?"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/v1/sessions/{session_id}/chat/stream",
            json={"message": "Still there?"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/v1/sessions/{session_id}/voice",
            files={"audio": ("a.wav", b"RIFF0000WAVE", "audio/wav")},
        ).status_code
        == 422
    )


def test_deterministic_message_ordering_with_identical_timestamps(session_env) -> None:
    """Verify sequence_number enforces deterministic order even with identical timestamps."""
    client: TestClient = session_env["client"]
    session_factory = session_env["session_factory"]

    agent = _create_agent(client)
    session_id = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()["id"]
    session_uuid = uuid.UUID(session_id)

    identical_ts = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    db: Session = session_factory()
    try:
        m3 = Message(
            session_id=session_uuid,
            sequence_number=3,
            role="user",
            content="Third message",
            created_at=identical_ts,
        )
        m1 = Message(
            session_id=session_uuid,
            sequence_number=1,
            role="user",
            content="First message",
            created_at=identical_ts,
        )
        m2 = Message(
            session_id=session_uuid,
            sequence_number=2,
            role="assistant",
            content="Second message",
            created_at=identical_ts,
        )
        db.add_all([m3, m1, m2])
        db.commit()
    finally:
        db.close()

    resp = client.get(f"/api/v1/sessions/{session_id}/messages?limit=2&offset=0")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert [m["content"] for m in body["items"]] == ["First message", "Second message"]
    assert [m["sequence_number"] for m in body["items"]] == [1, 2]

    page2 = client.get(f"/api/v1/sessions/{session_id}/messages?limit=2&offset=2").json()
    assert [m["content"] for m in page2["items"]] == ["Third message"]

    # No public endpoint allows arbitrary system-role message insertion
    assert (
        client.post(f"/api/v1/sessions/{session_id}/messages", json={"role": "system"}).status_code
        == 405
    )


def test_agent_config_snapshot_consistency_and_deactivation_during_session(
    session_env,
) -> None:
    """Verify ongoing session preserves initial agent snapshot despite later agent edits."""
    client: TestClient = session_env["client"]
    agent = _create_agent(
        client,
        system_prompt="SNAPSHOT_PROMPT",
        voice="af_heart",
        temperature=0.2,
        max_tokens=50,
    )
    session_obj = client.post("/api/v1/sessions", json={"agent_id": agent["id"]}).json()
    session_id = session_obj["id"]

    # Update the agent after session creation
    patch_resp = client.patch(
        f"/api/v1/agents/{agent['id']}",
        json={
            "system_prompt": "MODIFIED_PROMPT",
            "voice": "af_bella",
            "temperature": 0.9,
            "max_tokens": 200,
        },
    )
    assert patch_resp.status_code == 200

    # Session retains its original immutable snapshot
    fetched_session = client.get(f"/api/v1/sessions/{session_id}").json()
    assert fetched_session["snapshot_voice"] == "af_heart"
    assert fetched_session["snapshot_temperature"] == pytest.approx(0.2)
    assert fetched_session["snapshot_max_tokens"] == 50

    # Deactivating the agent mid-session blocks new turns, but allows read & end
    assert client.delete(f"/api/v1/agents/{agent['id']}").status_code == 204
    assert (
        client.post(
            f"/api/v1/sessions/{session_id}/chat",
            json={"message": "Turn after deactivation"},
        ).status_code
        == 422
    )
    assert client.get(f"/api/v1/sessions/{session_id}/messages").status_code == 200
    assert (
        client.post(
            f"/api/v1/sessions/{session_id}/end",
            json={"status": "completed"},
        ).status_code
        == 200
    )


def test_session_lock_manager_prevents_unbounded_growth() -> None:
    """Verify SessionLockManager cleans up released session entries."""
    locks = SessionLockManager()
    sids = [uuid.uuid4() for _ in range(10)]
    for sid in sids:
        assert locks.acquire(sid) is True
        assert locks.acquire(sid) is False
        locks.release(sid)
    assert locks.active_lock_count == 0
