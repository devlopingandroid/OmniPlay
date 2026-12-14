"""Automated database, migration, schema, and API tests for Phase 4.2."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.core.database import create_db_engine, get_db
from backend.core.dependencies import Principal, get_current_principal
from backend.core.security import SUPPORTED_API_SCOPES
from backend.main import app
from backend.models import Agent, ConversationSession, Message
from backend.schemas import (
    AgentCreate,
    AgentResponse,
    AgentUpdate,
    MessageCreate,
    MessageResponse,
    SessionCreate,
    SessionResponse,
)
from tests.conftest import authenticate_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def _make_alembic_config(database_url: str) -> Config:
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


@pytest.fixture()
def migrated_db(tmp_path: Path):
    """Create an isolated temporary SQLite DB migrated with Alembic."""
    db_file = tmp_path / "test_voiceai.db"
    database_url = f"sqlite:///{db_file}"

    command.upgrade(_make_alembic_config(database_url), "head")

    engine = create_db_engine(database_url)
    testing_session_local = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )

    try:
        yield {
            "database_url": database_url,
            "engine": engine,
            "session_factory": testing_session_local,
        }
    finally:
        engine.dispose()


@pytest.fixture()
def db_session(migrated_db) -> Session:
    """Provide a clean SQLAlchemy session bound to the isolated test DB."""
    session = migrated_db["session_factory"]()
    try:
        yield session
    finally:
        session.close()


def test_database_connectivity(db_session: Session) -> None:
    """Verify basic database query execution on the isolated SQLite DB."""
    result = db_session.execute(text("SELECT 1")).scalar_one()
    assert result == 1


def test_migration_upgrade_downgrade_and_idempotency(tmp_path: Path) -> None:
    """Verify Alembic upgrade, repeated upgrade idempotency, and downgrade."""
    db_file = tmp_path / "migration_cycle.db"
    database_url = f"sqlite:///{db_file}"
    cfg = _make_alembic_config(database_url)

    command.upgrade(cfg, "head")
    # Repeated upgrade should succeed without duplicating tables
    command.upgrade(cfg, "head")

    engine = create_engine(database_url)
    try:
        tables = set(inspect(engine).get_table_names())
        assert {"agents", "sessions", "messages", "alembic_version"}.issubset(tables)
    finally:
        engine.dispose()

    command.downgrade(cfg, "base")
    engine = create_engine(database_url)
    try:
        tables_after_downgrade = set(inspect(engine).get_table_names())
        assert "agents" not in tables_after_downgrade
        assert "sessions" not in tables_after_downgrade
        assert "messages" not in tables_after_downgrade
    finally:
        engine.dispose()


def test_table_creation_and_schema_details(migrated_db) -> None:
    """Verify expected tables, columns, and indexes exist via migrations."""
    inspector = inspect(migrated_db["engine"])
    tables = set(inspector.get_table_names())
    assert {"agents", "sessions", "messages", "alembic_version"} <= tables

    agent_cols = {col["name"] for col in inspector.get_columns("agents")}
    assert {
        "id",
        "name",
        "description",
        "system_prompt",
        "model_profile",
        "llm_model",
        "stt_model",
        "stt_beam_size",
        "tts_model",
        "tts_runtime",
        "voice",
        "vocabulary_hints",
        "language",
        "temperature",
        "max_tokens",
        "is_active",
        "created_at",
        "updated_at",
    } <= agent_cols

    session_cols = {col["name"] for col in inspector.get_columns("sessions")}
    assert {"id", "agent_id", "status", "started_at", "ended_at"} <= session_cols

    message_cols = {col["name"] for col in inspector.get_columns("messages")}
    assert {"id", "session_id", "role", "content", "created_at"} <= message_cols

    message_indexes = {idx["name"] for idx in inspector.get_indexes("messages")}
    assert "ix_messages_session_id_created_at" in message_indexes


def test_agent_creation_retrieval_and_non_unique_names(db_session: Session) -> None:
    """Verify agent creation, UUID generation, retrieval, and duplicate names."""
    agent_one = Agent(
        name="Ava Support",
        description="Frontline assistant",
        system_prompt="You are a concise support agent.",
    )
    agent_two = Agent(
        name="Ava Support",
        system_prompt="You are a second support agent with the same name.",
    )

    db_session.add_all([agent_one, agent_two])
    db_session.commit()

    assert isinstance(agent_one.id, uuid.UUID)
    assert isinstance(agent_two.id, uuid.UUID)
    assert agent_one.id != agent_two.id
    assert agent_one.created_at is not None
    assert agent_one.updated_at is not None

    fetched = db_session.get(Agent, agent_one.id)
    assert fetched is not None
    assert fetched.name == "Ava Support"
    assert fetched.llm_model == "qwen3:1.7b"
    assert fetched.stt_model == "base.en"
    assert fetched.stt_beam_size == 1
    assert fetched.tts_model == "hexgrad/Kokoro-82M"
    assert fetched.tts_runtime == "onnx"
    assert fetched.model_profile == "fast"
    assert fetched.voice == "af_heart"
    assert fetched.language == "en"
    assert fetched.temperature == pytest.approx(0.3)
    assert fetched.max_tokens == 60
    assert fetched.is_active is True

    schema_obj = AgentResponse.model_validate(fetched)
    assert schema_obj.id == agent_one.id


def test_agent_configuration_persistence(db_session: Session) -> None:
    """Verify custom agent configuration values persist accurately."""
    agent = Agent(
        name="Custom Agent",
        description="Custom pipeline settings",
        system_prompt="Answer in French.",
        llm_model="qwen3:4b",
        stt_model="medium",
        tts_model="hexgrad/Kokoro-82M",
        voice="ff_siwis",
        language="fr",
        temperature=0.75,
        max_tokens=150,
        is_active=False,
    )
    db_session.add(agent)
    db_session.commit()
    db_session.expire_all()

    persisted = db_session.execute(
        select(Agent).where(Agent.id == agent.id)
    ).scalar_one()

    assert persisted.description == "Custom pipeline settings"
    assert persisted.llm_model == "qwen3:4b"
    assert persisted.stt_model == "medium"
    assert persisted.voice == "ff_siwis"
    assert persisted.language == "fr"
    assert persisted.temperature == pytest.approx(0.75)
    assert persisted.max_tokens == 150
    assert persisted.is_active is False


def test_session_and_message_creation_and_chronological_history(
    db_session: Session,
) -> None:
    """Verify session/message relationships and deterministic chronological ordering."""
    agent = Agent(name="History Agent", system_prompt="Be concise.")
    db_session.add(agent)
    db_session.flush()

    session_obj = ConversationSession(agent_id=agent.id, status="active")
    db_session.add(session_obj)
    db_session.flush()

    base_time = datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)
    msg_third = Message(
        session_id=session_obj.id,
        role="assistant",
        content="I am doing well!",
        created_at=base_time + timedelta(seconds=2),
    )
    msg_first = Message(
        session_id=session_obj.id,
        role="system",
        content="Session initialized.",
        created_at=base_time,
    )
    msg_second = Message(
        session_id=session_obj.id,
        role="user",
        content="Hello Ava, how are you?",
        created_at=base_time + timedelta(seconds=1),
    )

    # Insert out of order intentionally to verify chronological retrieval
    db_session.add_all([msg_third, msg_first, msg_second])
    db_session.commit()
    db_session.expire_all()

    loaded_session = db_session.get(ConversationSession, session_obj.id)
    assert loaded_session is not None
    assert loaded_session.agent.id == agent.id
    assert [m.role for m in loaded_session.messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert [m.content for m in loaded_session.messages] == [
        "Session initialized.",
        "Hello Ava, how are you?",
        "I am doing well!",
    ]

    ordered_rows = db_session.execute(
        select(Message)
        .where(Message.session_id == session_obj.id)
        .order_by(Message.created_at.asc())
    ).scalars().all()
    assert [row.id for row in ordered_rows] == [
        msg_first.id,
        msg_second.id,
        msg_third.id,
    ]
    assert SessionResponse.model_validate(loaded_session).status == "active"
    assert MessageResponse.model_validate(ordered_rows[0]).role == "system"


def test_foreign_key_enforcement(db_session: Session) -> None:
    """Verify PRAGMA foreign_keys=ON rejects orphan sessions and messages."""
    fk_enabled = db_session.execute(text("PRAGMA foreign_keys")).scalar_one()
    assert fk_enabled == 1

    orphan_session = ConversationSession(
        agent_id=uuid.uuid4(),
        status="active",
    )
    db_session.add(orphan_session)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    orphan_message = Message(
        session_id=uuid.uuid4(),
        role="user",
        content="Orphan message",
    )
    db_session.add(orphan_message)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_invalid_role_status_and_schema_validation(db_session: Session) -> None:
    """Verify ORM, DB check constraints, and Pydantic schema validations."""
    agent = Agent(name="Validator", system_prompt="Validate inputs.")
    db_session.add(agent)
    db_session.flush()
    session_obj = ConversationSession(agent_id=agent.id, status="active")
    db_session.add(session_obj)
    db_session.commit()

    # ORM-level validation
    with pytest.raises(ValueError):
        ConversationSession(agent_id=agent.id, status="invalid_status")

    with pytest.raises(ValueError):
        Message(session_id=session_obj.id, role="moderator", content="Hi")

    # DB-level CHECK constraint validation via raw SQL
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO sessions (id, agent_id, status, started_at) "
                "VALUES (:id, :agent_id, 'bogus', CURRENT_TIMESTAMP)"
            ),
            {"id": uuid.uuid4().hex, "agent_id": agent.id.hex},
        )
    db_session.rollback()

    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO messages (id, session_id, role, content, created_at) "
                "VALUES (:id, :session_id, 'tool', 'bad', CURRENT_TIMESTAMP)"
            ),
            {"id": uuid.uuid4().hex, "session_id": session_obj.id.hex},
        )
    db_session.rollback()

    # Pydantic validation rules
    with pytest.raises(ValidationError):
        AgentCreate(name="   ", system_prompt="Valid prompt")

    with pytest.raises(ValidationError):
        AgentCreate(name="Valid", system_prompt="   ")

    with pytest.raises(ValidationError):
        AgentCreate(name="Valid", system_prompt="Valid", temperature=2.5)

    with pytest.raises(ValidationError):
        AgentCreate(name="Valid", system_prompt="Valid", max_tokens=0)

    with pytest.raises(ValidationError):
        AgentUpdate(name=None)

    with pytest.raises(ValidationError):
        AgentUpdate(system_prompt=None)

    # Partial update allowing nullable description while preserving other omissions
    partial = AgentUpdate(description=None, voice="af_bella")
    assert partial.model_dump(exclude_unset=True) == {
        "description": None,
        "voice": "af_bella",
    }

    with pytest.raises(ValidationError):
        SessionCreate(agent_id=agent.id, status="unknown")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        MessageCreate(session_id=session_obj.id, role="bad", content="hi")  # type: ignore[arg-type]


def test_agent_deletion_policy_protects_historical_sessions(
    db_session: Session,
) -> None:
    """Verify RESTRICT prevents deleting agents with sessions, but allows unused removal."""
    used_agent = Agent(name="Used Agent", system_prompt="Keep history.")
    unused_agent = Agent(name="Unused Agent", system_prompt="Can be deleted.")
    db_session.add_all([used_agent, unused_agent])
    db_session.flush()

    session_obj = ConversationSession(agent_id=used_agent.id, status="completed")
    db_session.add(session_obj)
    db_session.commit()

    # Deleting an agent with existing sessions must fail (ON DELETE RESTRICT)
    db_session.delete(used_agent)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Soft deactivation keeps historical session intact
    used_agent.is_active = False
    db_session.commit()
    assert db_session.get(ConversationSession, session_obj.id) is not None

    # Deleting an agent with no sessions succeeds
    db_session.delete(unused_agent)
    db_session.commit()
    assert db_session.get(Agent, unused_agent.id) is None


def test_database_session_cleanup_and_transaction_rollback(
    migrated_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify get_db closes sessions and rolls back failed transactions."""
    closed_flags: list[bool] = []
    rolled_back_flags: list[bool] = []

    raw_factory = migrated_db["session_factory"]

    class TrackedSession:
        def __init__(self) -> None:
            self._inner = raw_factory()

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def rollback(self) -> None:
            rolled_back_flags.append(True)
            self._inner.rollback()

        def close(self) -> None:
            closed_flags.append(True)
            self._inner.close()

    monkeypatch.setattr("backend.core.database.SessionLocal", TrackedSession)

    # Normal lifecycle closes session cleanly
    gen = get_db()
    session_ok = next(gen)
    session_ok.add(Agent(name="Committed Agent", system_prompt="Saved."))
    session_ok.commit()
    with pytest.raises(StopIteration):
        next(gen)
    assert closed_flags == [True]
    assert rolled_back_flags == []

    # Exception lifecycle rolls back uncommitted work and still closes session
    gen_err = get_db()
    session_fail = next(gen_err)
    session_fail.add(Agent(name="Uncommitted Agent", system_prompt="Should rollback."))
    with pytest.raises(RuntimeError, match="boom"):
        gen_err.throw(RuntimeError("boom"))

    assert rolled_back_flags == [True]
    assert closed_flags == [True, True]

    verify_session = raw_factory()
    try:
        names = verify_session.execute(select(Agent.name)).scalars().all()
        assert names == ["Committed Agent"]
    finally:
        verify_session.close()


def test_phase_4_1_endpoints_still_work(migrated_db) -> None:
    """Verify Phase 4.1 root, liveness, and authenticated model catalogue endpoints."""
    def override_get_db_ok():
        session = migrated_db["session_factory"]()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db_ok
    try:
        with TestClient(app) as client:
            root_resp = client.get("/")
            assert root_resp.status_code == 200
            assert root_resp.json() == {
                "name": "Voice AI Platform",
                "version": "0.1.0",
                "status": "running",
                "documentation": "/docs",
            }

            health_resp = client.get("/api/v1/health")
            assert health_resp.status_code == 200
            assert health_resp.json() == {
                "status": "ok",
                "service": "Voice AI Platform",
                "version": "0.1.0",
                "models_verified": False,
            }

            authenticate_client(client, migrated_db["session_factory"], email="models-check@example.com")
            models_resp = client.get("/api/v1/models")
            assert models_resp.status_code == 200
            body = models_resp.json()
            assert body["availability_verified"] is False
            components = {item["component"] for item in body["models"]}
            assert components == {"llm", "stt", "tts", "vad", "embedding"}
    finally:
        app.dependency_overrides.clear()


def test_database_readiness_endpoint_success_and_failure(migrated_db) -> None:
    """Verify /api/v1/health/ready returns 200 when healthy and 503 on DB error."""
    def override_get_db_ok():
        session = migrated_db["session_factory"]()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db_ok
    try:
        with TestClient(app) as client:
            authenticate_client(client, migrated_db["session_factory"], email="ready-check@example.com")
            resp = client.get("/api/v1/health/ready")
            assert resp.status_code == 200
            assert resp.json() == {
                "status": "ready",
                "service": "Voice AI Platform",
                "version": "0.1.0",
                "database": "connected",
                "models_verified": False,
            }
    finally:
        app.dependency_overrides.clear()

    class FailingSession:
        def execute(self, _stmt):
            raise SQLAlchemyError("secret_password_or_internal_path_C:/secret/voiceai.db")

    def override_get_db_fail():
        yield FailingSession()

    def override_principal():
        return Principal(
            user_id=uuid.uuid4(),
            email="ready-check@example.com",
            display_name="Ready Check",
            is_admin=True,
            auth_type="jwt",
            scopes=SUPPORTED_API_SCOPES,
        )

    app.dependency_overrides[get_db] = override_get_db_fail
    app.dependency_overrides[get_current_principal] = override_principal
    try:
        with TestClient(app) as client:
            resp = client.get("/api/v1/health/ready")
            assert resp.status_code == 503
            payload = resp.json()
            assert payload == {
                "status": "not_ready",
                "service": "Voice AI Platform",
                "version": "0.1.0",
                "database": "unavailable",
                "models_verified": False,
            }
            assert "secret" not in resp.text
            assert "voiceai.db" not in resp.text
    finally:
        app.dependency_overrides.clear()
