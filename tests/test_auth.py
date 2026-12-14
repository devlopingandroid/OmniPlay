"""Deterministic authentication, JWT, refresh rotation, and API key tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import jwt
import pytest
from sqlalchemy.orm import sessionmaker

from backend import cli as backend_cli
from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.core.security import (
    AuthConfigurationError,
    TokenVerificationError,
    decode_access_token,
    validate_auth_settings,
)
from backend.main import app
from backend.models import APIKey, Agent, User
from backend.services.auth_service import register_user
from tests.conftest import upgrade_temp_db


@pytest.fixture()
def auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated migrated DB + TestClient with configurable registration flag."""
    db_file = tmp_path / "test_auth.db"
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
        JWT_SECRET_KEY="m3Q9zL7wR2tY5pN8vB1xC4kF6hJ0dS9aG2eU5rT8wZ",
        PUBLIC_REGISTRATION_ENABLED=True,
        COOKIE_SECURE=False,
        RATE_LIMIT_ENABLED=False,
    )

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

    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "session_factory": session_factory,
                "settings": test_settings,
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_secret_configuration_validation() -> None:
    """Startup secret validation fails clearly on missing or weak secrets."""
    with pytest.raises(AuthConfigurationError):
        validate_auth_settings(Settings(JWT_SECRET_KEY=""))
    with pytest.raises(AuthConfigurationError):
        validate_auth_settings(Settings(JWT_SECRET_KEY="short"))
    with pytest.raises(AuthConfigurationError):
        validate_auth_settings(
            Settings(JWT_SECRET_KEY="please-replace-with-your-secret-key-value-here")
        )
    validate_auth_settings(
        Settings(JWT_SECRET_KEY="a8f39b2e19c47d60f2a5b8d4c19e73f0a2b4c6d8e0f1")
    )


def test_swagger_security_schemes_and_endpoint_requirements(auth_env) -> None:
    """Swagger can send either credential, with accurate public and JWT-only locks."""
    client = auth_env["client"]
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "SwaggerUIBundle" in docs.text
    schema = client.get("/openapi.json").json()
    schemes = schema["components"]["securitySchemes"]
    assert schemes["BearerAuth"]["type"] == "http"
    assert schemes["BearerAuth"]["scheme"] == "bearer"
    assert schemes["BearerAuth"]["bearerFormat"] == "JWT"
    assert schemes["DeveloperAPIKey"]["type"] == "apiKey"
    assert schemes["DeveloperAPIKey"]["in"] == "header"
    assert schemes["DeveloperAPIKey"]["name"] == "X-API-Key"
    assert not schema.get("security")
    public = {
        "/", "/api/v1/health", "/api/v1/auth/register", "/api/v1/auth/login",
        "/api/v1/auth/refresh", "/api/v1/auth/logout",
    }
    for path, operations in schema["paths"].items():
        for operation in operations.values():
            security = operation.get("security", [])
            if path in public:
                assert not security, path
            elif (
                path == "/api/v1/auth/me"
                or path.startswith("/api/v1/api-keys")
                or path.startswith("/api/v1/credentials")
            ):
                assert security == [{"BearerAuth": []}], path
            else:
                # Separate objects mean OR, not a requirement to supply both credentials.
                assert security == [{"BearerAuth": []}, {"DeveloperAPIKey": []}], path


def test_swagger_credentials_preserve_validation_and_precedence(auth_env) -> None:
    """Exercise the exact headers Swagger sends, including conflicting credentials."""
    client = auth_env["client"]
    assert client.post(
        "/api/v1/auth/register",
        json={"email": "swagger@example.com", "display_name": "Swagger", "password": "Password123!"},
    ).status_code == 201
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "swagger@example.com", "password": "Password123!"},
    ).json()["access_token"]
    jwt_headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/v1/auth/me", headers=jwt_headers).status_code == 200
    created = client.post(
        "/api/v1/api-keys", headers=jwt_headers,
        json={"name": "Swagger", "scopes": ["agents:read"]},
    )
    assert created.status_code == 201
    key = created.json()["api_key"]
    key_headers = {"X-API-Key": key}
    assert client.get("/api/v1/agents", headers=key_headers).status_code == 200
    assert client.get("/api/v1/auth/me", headers=key_headers).status_code == 403
    assert client.post(
        "/api/v1/agents", headers=key_headers,
        json={"name": "Denied", "system_prompt": "Denied"},
    ).status_code == 403
    for value in ("Bearer invalid", "Bearer", "Basic invalid", "ApiKey invalid"):
        response = client.get(
            "/api/v1/agents", headers={**key_headers, "Authorization": value},
        )
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
    assert client.get(
        "/api/v1/agents", headers={**jwt_headers, "X-API-Key": "invalid"},
    ).status_code == 200
    assert client.get("/api/v1/agents").status_code == 401
    assert client.get("/api/v1/agents", headers={"X-API-Key": "invalid"}).status_code == 401
    assert client.delete(
        f"/api/v1/api-keys/{created.json()['id']}", headers=jwt_headers,
    ).status_code == 204
    assert client.get("/api/v1/agents", headers=key_headers).status_code == 401


def test_registration_flag_email_normalization_and_password_hashing(
    auth_env,
) -> None:
    """Verify public registration toggle, Argon2id hashing, and duplicate rejection."""
    client: TestClient = auth_env["client"]
    settings: Settings = auth_env["settings"]

    # Disabled by default in private installs -> 403
    settings.PUBLIC_REGISTRATION_ENABLED = False
    disabled_resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "display_name": "Alice",
            "password": "Password123!",
        },
    )
    assert disabled_resp.status_code == 403

    # Weak password rejected
    settings.PUBLIC_REGISTRATION_ENABLED = True
    weak_resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "display_name": "Alice",
            "password": "passwordonly",
        },
    )
    assert weak_resp.status_code == 422

    # Valid registration normalizes email and hashes with Argon2id
    ok_resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": "  Alice@Example.COM ",
            "display_name": "Alice",
            "password": "Password123!",
        },
    )
    assert ok_resp.status_code == 201
    user_json = ok_resp.json()
    assert user_json["email"] == "alice@example.com"
    assert user_json["is_admin"] is False
    assert "password" not in ok_resp.text.lower()

    # Duplicate normalized email rejected with 409
    dup_resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": "ALICE@example.com",
            "display_name": "Alice Clone",
            "password": "Password123!",
        },
    )
    assert dup_resp.status_code == 409

    with auth_env["session_factory"]() as db:
        row = db.get(User, user_json["id"] if False else __import__("uuid").UUID(user_json["id"]))
        assert row is not None
        assert row.password_hash.startswith("$argon2id$")


def test_login_jwt_claims_refresh_rotation_replay_and_logout(auth_env) -> None:
    """Verify login, JWT strict verification, rotation, replay family revocation, and logout."""
    client: TestClient = auth_env["client"]
    settings: Settings = auth_env["settings"]

    reg = client.post(
        "/api/v1/auth/register",
        json={
            "email": "bob@example.com",
            "display_name": "Bob",
            "password": "SecretPass123",
        },
    )
    assert reg.status_code == 201
    user_id = reg.json()["id"]

    # Generic login failure for wrong password and unknown email
    bad_pw = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "WrongPassword1"},
    )
    bad_email = client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword1"},
    )
    assert bad_pw.status_code == 401
    assert bad_email.status_code == 401
    assert bad_pw.json()["detail"] == bad_email.json()["detail"] == "Invalid email or password."

    # Valid login returns access token, sets HttpOnly cookie, and passes /me
    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "SecretPass123"},
    )
    assert login_resp.status_code == 200
    body = login_resp.json()
    access1 = body["access_token"]
    refresh1 = body["refresh_token"]
    assert settings.REFRESH_COOKIE_NAME in login_resp.cookies

    me_resp = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access1}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "bob@example.com"

    # Tampered signature / wrong audience / expired JWT rejected
    bad_aud = jwt.encode(
        {
            "sub": user_id,
            "type": "access",
            "iss": settings.JWT_ISSUER,
            "aud": "wrong-audience",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    with pytest.raises(TokenVerificationError):
        decode_access_token(bad_aud, settings)

    expired_tok = jwt.encode(
        {
            "sub": user_id,
            "type": "access",
            "iss": settings.JWT_ISSUER,
            "aud": settings.JWT_AUDIENCE,
            "exp": datetime.now(UTC) - timedelta(seconds=5),
        },
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    assert (
        client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {expired_tok}"},
        ).status_code
        == 401
    )

    # Refresh token rotates cleanly
    ref_resp = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh1},
    )
    assert ref_resp.status_code == 200
    refresh2 = ref_resp.json()["refresh_token"]
    assert refresh2 != refresh1

    # Replaying refresh1 detects reuse and revokes ENTIRE family (so refresh2 also fails!)
    replay_resp = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh1},
    )
    assert replay_resp.status_code == 401
    assert "reuse" in replay_resp.json()["detail"].lower()

    after_replay = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh2},
    )
    assert after_replay.status_code == 401

    # New login -> logout revokes refresh token
    login2 = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "SecretPass123"},
    ).json()
    logout_resp = client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": login2["refresh_token"]},
    )
    assert logout_resp.status_code == 200
    assert (
        client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": login2["refresh_token"]},
        ).status_code
        == 401
    )

    # Inactive user cannot log in or use access token
    with auth_env["session_factory"]() as db:
        u = db.get(User, __import__("uuid").UUID(user_id))
        assert u is not None
        u.is_active = False
        db.commit()

    assert (
        client.post(
            "/api/v1/auth/login",
            json={"email": "bob@example.com", "password": "SecretPass123"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {login2['access_token']}"},
        ).status_code
        == 401
    )


def test_developer_api_keys_lifecycle_and_security(auth_env) -> None:
    """Verify API key secret shown once, prefix/digest hygiene, revocation, and expiry."""
    client: TestClient = auth_env["client"]
    client.post(
        "/api/v1/auth/register",
        json={
            "email": "dev@example.com",
            "display_name": "Dev",
            "password": "DevPassword123",
        },
    )
    jwt_token = client.post(
        "/api/v1/auth/login",
        json={"email": "dev@example.com", "password": "DevPassword123"},
    ).json()["access_token"]
    jwt_headers = {"Authorization": f"Bearer {jwt_token}"}

    created = client.post(
        "/api/v1/api-keys",
        headers=jwt_headers,
        json={
            "name": "Backend Integration",
            "scopes": ["agents:read", "inference:execute"],
            "expires_in_days": 30,
        },
    )
    assert created.status_code == 201
    key_data = created.json()
    raw_key = key_data["api_key"]
    key_id = key_data["id"]
    assert raw_key.startswith("omni_")
    assert key_data["key_prefix"] == raw_key[:13]

    # List & get do NOT expose full secret or digest
    listed = client.get("/api/v1/api-keys", headers=jwt_headers)
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert "api_key" not in listed.text
    assert "key_digest" not in listed.text

    fetched = client.get(f"/api/v1/api-keys/{key_id}", headers=jwt_headers)
    assert fetched.status_code == 200
    assert "api_key" not in fetched.json()

    # API key works with Authorization: ApiKey and X-API-Key on scoped route
    assert (
        client.get(
            "/api/v1/agents",
            headers={"Authorization": f"ApiKey {raw_key}"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/v1/agents",
            headers={"X-API-Key": raw_key},
        ).status_code
        == 200
    )

    # API key CANNOT manage API keys (JWT required -> 403)
    assert (
        client.get(
            "/api/v1/api-keys",
            headers={"Authorization": f"ApiKey {raw_key}"},
        ).status_code
        == 403
    )

    # Revoke key idempotently and confirm immediate rejection
    assert client.delete(f"/api/v1/api-keys/{key_id}", headers=jwt_headers).status_code == 204
    assert client.delete(f"/api/v1/api-keys/{key_id}", headers=jwt_headers).status_code == 204
    assert (
        client.get(
            "/api/v1/agents",
            headers={"Authorization": f"ApiKey {raw_key}"},
        ).status_code
        == 401
    )

    # Expired key rejected
    created2 = client.post(
        "/api/v1/api-keys",
        headers=jwt_headers,
        json={"name": "Short Key", "scopes": ["agents:read"], "expires_in_days": 1},
    ).json()
    with auth_env["session_factory"]() as db:
        row = db.get(APIKey, __import__("uuid").UUID(created2["id"]))
        assert row is not None
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        db.commit()

    assert (
        client.get(
            "/api/v1/agents",
            headers={"Authorization": f"ApiKey {created2['api_key']}"},
        ).status_code
        == 401
    )


def test_cli_admin_bootstrap_and_legacy_agent_assignment(auth_env) -> None:
    """Verify local admin CLI creates admin even when public registration is off and assigns legacy agents."""
    settings: Settings = auth_env["settings"]
    settings.PUBLIC_REGISTRATION_ENABLED = False
    session_factory = auth_env["session_factory"]

    with session_factory() as db:
        legacy = Agent(name="Pre48 Legacy Agent", system_prompt="Legacy prompt", owner_id=None)
        db.add(legacy)
        db.commit()
        legacy_id = legacy.id

        # Non-admin registered explicitly must NOT inherit unowned legacy agent automatically
        other = register_user(
            db,
            email="other@example.com",
            display_name="Other",
            password="OtherPass123",
            settings=settings,
            enforce_public_flag=False,
        )
        assert db.get(Agent, legacy_id).owner_id is None

    with (
        patch.object(backend_cli, "SessionLocal", session_factory),
        patch.object(backend_cli, "get_settings", return_value=settings),
    ):
        rc = backend_cli.main(
            [
                "create-user",
                "--email",
                "admin@example.com",
                "--name",
                "Platform Admin",
                "--password",
                "AdminPass123!",
                "--admin",
            ]
        )
        assert rc == 0

        with session_factory() as db:
            admin = db.query(User).filter(User.email == "admin@example.com").one()
            assert admin.is_admin is True
            admin_id = admin.id

        rc_assign = backend_cli.main(
            ["assign-legacy-agents", "--user-id", str(admin_id)]
        )
        assert rc_assign == 0

    with session_factory() as db:
        assert db.get(Agent, legacy_id).owner_id == admin_id
        assert db.get(Agent, legacy_id).owner_id != other.id
