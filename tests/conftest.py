"""Shared pytest configuration and deterministic authentication helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Configure deterministic test-only signing key before any backend.main import.
os.environ.setdefault(
    "JWT_SECRET_KEY",
    "k9X2mP8qR4vT7wZ1yB5nL3jF6hD0cA9sE2uG4vK7xN1p",
)
os.environ.setdefault("COOKIE_SECURE", "false")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.services.auth_service import issue_token_pair, register_user

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def upgrade_temp_db(database_url: str) -> None:
    """Apply all Alembic migrations to an isolated temporary database."""
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")


def authenticate_client(
    client: TestClient,
    session_factory: sessionmaker,
    *,
    email: str = "testuser@example.com",
    display_name: str = "Test User",
    password: str = "TestPass123!",
    is_admin: bool = False,
    attach_to_client: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Create a user in the isolated DB, issue a JWT, and optionally attach it to client."""
    active_settings = settings or get_settings()
    with session_factory() as db:
        user = register_user(
            db,
            email=email,
            display_name=display_name,
            password=password,
            settings=active_settings,
            is_admin=is_admin,
            enforce_public_flag=False,
        )
        access_token, _ttl, refresh_token = issue_token_pair(
            db,
            user=user,
            settings=active_settings,
        )

    headers = {"Authorization": f"Bearer {access_token}"}
    if attach_to_client:
        client.headers.update(headers)
    return {
        "user": user,
        "access_token": access_token,
        "refresh_token": refresh_token,
        "headers": headers,
    }


def get_ws_ticket(client: TestClient, session_id: str, headers: dict[str, str] | None = None) -> str:
    """Acquire a short-lived WS connection ticket for an active owned session."""
    resp = client.post(f"/api/v1/sessions/{session_id}/token", headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()["ticket"]


@pytest.fixture()
def kb_env(tmp_path: Path):
    """Isolated migrated DB + temp private storage + authenticated primary & secondary users."""
    db_file = tmp_path / "test_kb.db"
    database_url = f"sqlite:///{db_file}"
    storage_dir = tmp_path / "kb_storage"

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

    test_settings = Settings(
        DATABASE_URL=database_url,
        KNOWLEDGE_STORAGE_DIR=str(storage_dir),
        KNOWLEDGE_AUTO_PROCESS_ON_UPLOAD=False,
        RATE_LIMIT_ENABLED=False,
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
    app.dependency_overrides[get_settings] = lambda: test_settings

    try:
        with TestClient(app) as client:
            alice = authenticate_client(
                client,
                testing_session_local,
                email="alice@example.com",
                display_name="Alice",
                settings=test_settings,
            )
            bob = authenticate_client(
                client,
                testing_session_local,
                email="bob@example.com",
                display_name="Bob",
                attach_to_client=False,
                settings=test_settings,
            )
            yield {
                "client": client,
                "session_factory": testing_session_local,
                "alice": alice,
                "bob": bob,
                "settings": test_settings,
                "storage_dir": storage_dir,
                "database_url": database_url,
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
