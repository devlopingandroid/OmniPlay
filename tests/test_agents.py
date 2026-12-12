"""Automated API and service tests for Phase 4.3 Agent Management."""

from pathlib import Path
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.models import Agent, ConversationSession, Message
from tests.conftest import authenticate_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


@pytest.fixture()
def isolated_env(tmp_path: Path):
    """Create an isolated migrated SQLite database and FastAPI TestClient."""
    db_file = tmp_path / "test_agents.db"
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
            auth_info = authenticate_client(client, testing_session_local)
            yield {
                "client": client,
                "session_factory": testing_session_local,
                "engine": engine,
                "user": auth_info["user"],
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _create_sample_agent(
    client: TestClient,
    *,
    name: str = "AI Interviewer",
    description: str | None = "An AI assistant for technical interviews.",
    system_prompt: str = (
        "You are a technical interviewer. Ask one question at a time "
        "and provide constructive feedback."
    ),
    **overrides,
) -> dict:
    payload = {
        "name": name,
        "description": description,
        "system_prompt": system_prompt,
        **overrides,
    }
    resp = client.post("/api/v1/agents", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_create_agent_success_defaults_and_unique_uuids(isolated_env) -> None:
    """Verify agent creation, centralized defaults, and unique UUID generation."""
    client: TestClient = isolated_env["client"]

    resp = client.post(
        "/api/v1/agents",
        json={
            "name": "AI Interviewer",
            "description": "An AI assistant for technical interviews.",
            "system_prompt": (
                "You are a technical interviewer. Ask one question at a time "
                "and provide constructive feedback."
            ),
        },
    )
    assert resp.status_code == 201
    data = resp.json()

    parsed_id = uuid.UUID(data["id"])
    assert str(parsed_id) == data["id"]
    assert data["name"] == "AI Interviewer"
    assert data["llm_model"] == "qwen3:1.7b"
    assert data["stt_model"] == "base.en"
    assert data["stt_beam_size"] == 1
    assert data["tts_model"] == "hexgrad/Kokoro-82M"
    assert data["tts_runtime"] == "onnx"
    assert data["model_profile"] == "fast"
    assert data["voice"] == "af_heart"
    assert data["language"] == "en"
    assert data["temperature"] == pytest.approx(0.3)
    assert data["max_tokens"] == 60
    assert data["is_active"] is True
    assert data["created_at"]
    assert data["updated_at"]

    # Duplicate names must succeed with distinct UUIDs
    second = _create_sample_agent(client, name="AI Interviewer")
    assert second["id"] != data["id"]


def test_create_agent_validation_rejections(isolated_env) -> None:
    """Verify invalid name, system_prompt, temperature, max_tokens, and models."""
    client: TestClient = isolated_env["client"]

    invalid_payloads = [
        {"name": "", "system_prompt": "Valid prompt."},
        {"name": "   ", "system_prompt": "Valid prompt."},
        {"name": "A" * 101, "system_prompt": "Valid prompt."},
        {"name": "Valid Agent", "system_prompt": ""},
        {"name": "Valid Agent", "system_prompt": "   "},
        {"name": "Valid Agent", "system_prompt": "Valid.", "temperature": -0.1},
        {"name": "Valid Agent", "system_prompt": "Valid.", "temperature": 2.1},
        {"name": "Valid Agent", "system_prompt": "Valid.", "max_tokens": 0},
        {"name": "Valid Agent", "system_prompt": "Valid.", "max_tokens": 5000},
        {"name": "Valid Agent", "system_prompt": "Valid.", "llm_model": "gpt-4o"},
        {"name": "Valid Agent", "system_prompt": "Valid.", "stt_model": "unknown-stt"},
        {"name": "Valid Agent", "system_prompt": "Valid.", "tts_model": "cloud-tts"},
        {"name": "Valid Agent", "system_prompt": "Valid.", "voice": "nonexistent_voice"},
    ]

    for bad_payload in invalid_payloads:
        resp = client.post("/api/v1/agents", json=bad_payload)
        assert resp.status_code == 422, f"Expected 422 for {bad_payload}, got {resp.status_code}"


def test_list_agents_pagination_search_and_active_filtering(isolated_env) -> None:
    """Verify listing, pagination, name search, deterministic order, and active filters."""
    client: TestClient = isolated_env["client"]

    a1 = _create_sample_agent(client, name="Alpha Support")
    a2 = _create_sample_agent(client, name="Beta Interviewer")
    a3 = _create_sample_agent(client, name="Gamma Interview Coach")
    a4 = _create_sample_agent(client, name="Delta Inactive", is_active=False)

    # Default listing excludes inactive agents
    default_resp = client.get("/api/v1/agents")
    assert default_resp.status_code == 200
    body = default_resp.json()
    assert body["total"] == 3
    assert body["limit"] == 20
    assert body["offset"] == 0
    returned_ids = {item["id"] for item in body["items"]}
    assert returned_ids == {a1["id"], a2["id"], a3["id"]}
    assert a4["id"] not in returned_ids

    # Deterministic pagination
    page1 = client.get("/api/v1/agents?limit=2&offset=0")
    page2 = client.get("/api/v1/agents?limit=2&offset=2")
    assert page1.status_code == 200
    assert page2.status_code == 200
    assert page1.json()["total"] == 3
    assert len(page1.json()["items"]) == 2
    assert len(page2.json()["items"]) == 1
    paginated_ids = {i["id"] for i in page1.json()["items"]} | {
        i["id"] for i in page2.json()["items"]
    }
    assert paginated_ids == {a1["id"], a2["id"], a3["id"]}

    # Invalid pagination parameters rejected
    assert client.get("/api/v1/agents?limit=0").status_code == 422
    assert client.get("/api/v1/agents?limit=101").status_code == 422
    assert client.get("/api/v1/agents?offset=-1").status_code == 422

    # Case-insensitive name search
    search_resp = client.get("/api/v1/agents?search=interview")
    assert search_resp.status_code == 200
    search_data = search_resp.json()
    assert search_data["total"] == 2
    assert {item["id"] for item in search_data["items"]} == {a2["id"], a3["id"]}

    # Active status filtering
    inactive_resp = client.get("/api/v1/agents?is_active=false")
    assert inactive_resp.status_code == 200
    assert inactive_resp.json()["total"] == 1
    assert inactive_resp.json()["items"][0]["id"] == a4["id"]

    active_resp = client.get("/api/v1/agents?is_active=true")
    assert active_resp.status_code == 200
    assert active_resp.json()["total"] == 3

    all_resp = client.get("/api/v1/agents?include_inactive=true")
    assert all_resp.status_code == 200
    assert all_resp.json()["total"] == 4


def test_retrieve_agent_by_uuid_unknown_and_invalid(isolated_env) -> None:
    """Verify GET /api/v1/agents/{agent_id} success, 404, and 422."""
    client: TestClient = isolated_env["client"]
    created = _create_sample_agent(client, name="Lookup Agent")

    get_resp = client.get(f"/api/v1/agents/{created['id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == created["id"]
    assert get_resp.json()["name"] == "Lookup Agent"

    missing_resp = client.get(f"/api/v1/agents/{uuid.uuid4()}")
    assert missing_resp.status_code == 404

    invalid_resp = client.get("/api/v1/agents/not-a-valid-uuid")
    assert invalid_resp.status_code == 422


def test_partial_update_explicit_null_validation_and_persistence(isolated_env) -> None:
    """Verify PATCH partial updates, null rejection, timestamps, and persistence."""
    client: TestClient = isolated_env["client"]
    created = _create_sample_agent(
        client,
        name="Original Name",
        description="Initial description",
        voice="af_heart",
        temperature=0.3,
    )
    agent_id = created["id"]

    # Partial update modifies only supplied fields and clears optional description
    patch_resp = client.patch(
        f"/api/v1/agents/{agent_id}",
        json={
            "voice": "af_bella",
            "temperature": 0.7,
            "max_tokens": 120,
            "description": None,
        },
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["id"] == agent_id
    assert updated["created_at"] == created["created_at"]
    assert updated["updated_at"] >= created["updated_at"]
    assert updated["name"] == "Original Name"
    assert updated["description"] is None
    assert updated["voice"] == "af_bella"
    assert updated["temperature"] == pytest.approx(0.7)
    assert updated["max_tokens"] == 120

    # Verify persistence across a fresh GET
    persisted = client.get(f"/api/v1/agents/{agent_id}")
    assert persisted.status_code == 200
    assert persisted.json()["voice"] == "af_bella"
    assert persisted.json()["description"] is None

    # Explicit null on required fields must fail with 422
    for field in ("name", "system_prompt", "llm_model", "temperature", "max_tokens", "is_active"):
        bad_patch = client.patch(f"/api/v1/agents/{agent_id}", json={field: None})
        assert bad_patch.status_code == 422

    # Unsupported model/voice in update rejected
    assert (
        client.patch(f"/api/v1/agents/{agent_id}", json={"voice": "bad_voice"}).status_code
        == 422
    )

    # Unknown and invalid UUID on PATCH
    assert client.patch(f"/api/v1/agents/{uuid.uuid4()}", json={"voice": "af_sky"}).status_code == 404
    assert client.patch("/api/v1/agents/bad-uuid", json={"voice": "af_sky"}).status_code == 422


def test_soft_deletion_idempotency_history_preservation_and_reactivation(
    isolated_env,
) -> None:
    """Verify soft delete, repeated delete, historical sessions, and reactivation."""
    client: TestClient = isolated_env["client"]
    session_factory = isolated_env["session_factory"]

    created = _create_sample_agent(client, name="Session Owner")
    agent_id = created["id"]
    agent_uuid = uuid.UUID(agent_id)

    # Create linked historical conversation session and message
    db: Session = session_factory()
    try:
        conv_session = ConversationSession(agent_id=agent_uuid, status="completed")
        db.add(conv_session)
        db.flush()
        msg = Message(
            session_id=conv_session.id,
            role="user",
            content="Please keep this history.",
        )
        db.add(msg)
        db.commit()
        session_id = conv_session.id
        message_id = msg.id
    finally:
        db.close()

    # Soft delete
    del_resp = client.delete(f"/api/v1/agents/{agent_id}")
    assert del_resp.status_code == 204
    assert del_resp.content == b""

    # Repeated delete is idempotent
    del_again_resp = client.delete(f"/api/v1/agents/{agent_id}")
    assert del_again_resp.status_code == 204

    # Excluded from default listing, but still retrievable by UUID
    list_resp = client.get("/api/v1/agents")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 0

    get_resp = client.get(f"/api/v1/agents/{agent_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["is_active"] is False

    # Historical session and message remain untouched
    verify_db: Session = session_factory()
    try:
        assert verify_db.get(Agent, agent_uuid) is not None
        assert verify_db.get(ConversationSession, session_id) is not None
        assert verify_db.get(Message, message_id) is not None
    finally:
        verify_db.close()

    # Reactivate via PATCH
    reactivate_resp = client.patch(
        f"/api/v1/agents/{agent_id}",
        json={"is_active": True},
    )
    assert reactivate_resp.status_code == 200
    assert reactivate_resp.json()["is_active"] is True

    list_after_reactivate = client.get("/api/v1/agents")
    assert list_after_reactivate.status_code == 200
    assert list_after_reactivate.json()["total"] == 1

    # Unknown and invalid UUID on DELETE
    assert client.delete(f"/api/v1/agents/{uuid.uuid4()}").status_code == 404
    assert client.delete("/api/v1/agents/invalid-uuid").status_code == 422


def test_agent_transaction_rollback_on_database_error(
    isolated_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failed DB commits roll back and return sanitized 500 error."""
    client: TestClient = isolated_env["client"]
    session_factory = isolated_env["session_factory"]

    rollback_called = False

    def override_failing_commit_db():
        db = session_factory()
        orig_commit = db.commit
        orig_rollback = db.rollback

        def failing_commit():
            raise SQLAlchemyError("secret_db_path_C:/private/voiceai.db")

        def tracked_rollback():
            nonlocal rollback_called
            rollback_called = True
            orig_rollback()

        monkeypatch.setattr(db, "commit", failing_commit)
        monkeypatch.setattr(db, "rollback", tracked_rollback)
        try:
            yield db
        finally:
            monkeypatch.setattr(db, "commit", orig_commit)
            db.close()

    app.dependency_overrides[get_db] = override_failing_commit_db
    try:
        resp = client.post(
            "/api/v1/agents",
            json={"name": "Rollback Agent", "system_prompt": "Do not persist."},
        )
        assert resp.status_code == 500
        assert rollback_called is True
        assert "secret_db_path" not in resp.text
        assert "voiceai.db" not in resp.text
    finally:
        app.dependency_overrides.clear()

    # Restore clean override and confirm nothing was persisted
    def override_clean_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_clean_db
    list_resp = client.get("/api/v1/agents")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 0


def test_swagger_and_existing_phase_4_1_4_2_endpoints(isolated_env) -> None:
    """Verify Swagger Agents tag and existing Phase 4.1/4.2 endpoints."""
    client: TestClient = isolated_env["client"]

    assert client.get("/").status_code == 200
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/health/ready").status_code == 200
    assert client.get("/api/v1/models").status_code == 200
    assert client.get("/docs").status_code == 200

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    openapi = openapi_resp.json()

    agents_path = openapi["paths"]["/api/v1/agents"]
    assert "Agents" in agents_path["post"]["tags"]
    assert "Agents" in agents_path["get"]["tags"]

    agent_item_path = openapi["paths"]["/api/v1/agents/{agent_id}"]
    assert "Agents" in agent_item_path["get"]["tags"]
    assert "Agents" in agent_item_path["patch"]["tags"]
    assert "Agents" in agent_item_path["delete"]["tags"]
