"""Phase 4.9 backend hardening, rate limiting, error envelope, CORS, and metrics tests."""

from __future__ import annotations

from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker
from starlette.websockets import WebSocketDisconnect

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.core.rate_limiter import InMemoryRateLimiter, extract_client_ip
from backend.main import app
from backend.services.model_manager import ModelManager, get_model_manager
from tests.conftest import authenticate_client, get_ws_ticket, upgrade_temp_db
from tests.test_websocket import ScriptedVADProvider


@pytest.fixture()
def hardening_env(tmp_path: Path):
    """Provide isolated migrated DB, enabled rate limits, and TestClient."""
    db_file = tmp_path / "test_hardening.db"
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
        JWT_SECRET_KEY="r4P9vT2mX7qL1wZ6yB8nK3jF5hD0cA9sE2uG4vK7xN1p",
        COOKIE_SECURE=False,
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_LOGIN_PER_MINUTE=3,
        RATE_LIMIT_REGISTER_PER_MINUTE=2,
        RATE_LIMIT_REST_PER_MINUTE=50,
        RATE_LIMIT_INFERENCE_PER_MINUTE=10,
        RATE_LIMIT_WS_CONNECT_PER_MINUTE=10,
        RATE_LIMIT_WS_MAX_CONCURRENT_SESSIONS=1,
        RATE_LIMIT_WS_AUDIO_FRAMES_PER_SECOND=3,
        RATE_LIMIT_MAX_BUCKETS=150,
    )
    manager = ModelManager(test_settings)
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
        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.model_manager = manager
            yield {
                "client": client,
                "session_factory": session_factory,
                "settings": test_settings,
            }
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_request_id_security_headers_and_cors_allowlist(hardening_env) -> None:
    """Verify X-Request-ID propagation, security headers, and strict CORS origins."""
    client: TestClient = hardening_env["client"]

    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    uuid.UUID(resp.headers["X-Request-ID"])
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["Referrer-Policy"] == "no-referrer"

    custom = client.get("/api/v1/health", headers={"X-Request-ID": "req-abc-123"})
    assert custom.headers["X-Request-ID"] == "req-abc-123"

    # Malformed request ID header is sanitized/replaced
    bad = client.get("/api/v1/health", headers={"X-Request-ID": "bad\nvalue/../../"})
    assert bad.headers["X-Request-ID"] != "bad\nvalue/../../"

    # CORS preflight allows configured localhost origin and omits untrusted origin
    ok_cors = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://127.0.0.1:8000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert ok_cors.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

    bad_cors = client.options(
        "/api/v1/health",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in bad_cors.headers


def test_standardized_sanitized_error_envelopes(hardening_env) -> None:
    """Verify consistent error envelope schema and zero stack/path leaks on 404/422/500."""
    client: TestClient = hardening_env["client"]
    auth = authenticate_client(
        client,
        hardening_env["session_factory"],
        settings=hardening_env["settings"],
    )
    headers = auth["headers"]

    r404 = client.get(f"/api/v1/agents/{uuid.uuid4()}", headers=headers)
    assert r404.status_code == 404
    body404 = r404.json()
    assert body404["error"]["code"] == "not_found"
    assert body404["error"]["request_id"] == r404.headers["X-Request-ID"]
    assert body404["detail"] == "Agent not found."

    r422 = client.post(
        "/api/v1/agents",
        headers=headers,
        json={"name": "", "system_prompt": ""},
    )
    assert r422.status_code == 422
    body422 = r422.json()
    assert body422["error"]["code"] == "validation_error"
    assert "request_id" in body422["error"]

    # Unhandled DB error triggers sanitized 500 without leaking traceback/paths
    class BrokenDB:
        def get(self, *_args, **_kwargs):
            raise RuntimeError("C:\\secret\\voiceai.db traceback internal")

        def scalar(self, *_args, **_kwargs):
            raise RuntimeError("C:\\secret\\voiceai.db traceback internal")

    def broken_db_dep():
        yield BrokenDB()

    app.dependency_overrides[get_db] = broken_db_dep
    r500 = client.get(f"/api/v1/agents/{uuid.uuid4()}", headers=headers)
    assert r500.status_code == 500
    body500 = r500.json()
    assert body500["error"]["code"] == "internal_error"
    assert "C:\\secret" not in r500.text
    assert "traceback" not in r500.text.lower()


def test_login_rate_limiting_proxy_header_safety_and_bounded_buckets(
    hardening_env,
) -> None:
    """Verify 429 Retry-After on login bursts and non-spoofable client IP resolution."""
    client: TestClient = hardening_env["client"]

    # TRUST_PROXY_HEADERS=False ignores spoofed X-Forwarded-For
    assert (
        extract_client_ip(
            direct_host="127.0.0.1",
            x_forwarded_for="203.0.113.99",
            trust_proxy_headers=False,
        )
        == "127.0.0.1"
    )
    assert (
        extract_client_ip(
            direct_host="127.0.0.1",
            x_forwarded_for="203.0.113.99, 10.0.0.1",
            trust_proxy_headers=True,
        )
        == "203.0.113.99"
    )

    for i in range(3):
        r = client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": f"198.51.100.{i + 1}"},
            json={"email": "nobody@example.com", "password": "BadPassword1"},
        )
        assert r.status_code == 401

    limited = client.post(
        "/api/v1/auth/login",
        headers={"X-Forwarded-For": "198.51.100.99"},
        json={"email": "nobody@example.com", "password": "BadPassword1"},
    )
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.json()["error"]["code"] == "rate_limit_exceeded"

    # Bounded bucket capacity evicts excess entries
    limiter = InMemoryRateLimiter(max_buckets=100)
    for i in range(150):
        limiter.check(f"k:{i}", limit=5, window_seconds=60.0)
    assert limiter.bucket_count() <= 100


def test_websocket_frame_rate_limit_and_concurrent_session_cap(hardening_env) -> None:
    """Verify WS max concurrent session cap and excessive binary frame protection."""
    client: TestClient = hardening_env["client"]
    auth = authenticate_client(
        client,
        hardening_env["session_factory"],
        email="ws-hardening@example.com",
        settings=hardening_env["settings"],
    )
    agent_id = client.post(
        "/api/v1/agents",
        json={"name": "WS Limit Agent", "system_prompt": "Short."},
    ).json()["id"]
    sess1 = client.post("/api/v1/sessions", json={"agent_id": agent_id}).json()["id"]
    sess2 = client.post("/api/v1/sessions", json={"agent_id": agent_id}).json()["id"]

    t1 = get_ws_ticket(client, sess1, headers=auth["headers"])
    t2 = get_ws_ticket(client, sess2, headers=auth["headers"])

    with client.websocket_connect(f"/ws/voice/{sess1}") as ws1:
        ws1.send_json({"type": "auth", "ticket": t1})
        assert ws1.receive_json()["type"] == "ready"
        assert ws1.receive_json()["type"] == "listening"

        # Exceed max concurrent WS sessions (=1) on another session
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/ws/voice/{sess2}") as ws2:
                ws2.send_json({"type": "auth", "ticket": t2})
                ws2.receive_json()

        # Exceed binary frame rate (=3/sec) -> error & disconnect
        for _ in range(3):
            ws1.send_bytes(b"\x00\x00" * 16)
        ws1.send_bytes(b"\x00\x00" * 16)
        err = ws1.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "audio_rate_limit_exceeded"


def test_metrics_endpoint_and_unmigrated_readiness_check(
    hardening_env,
    tmp_path: Path,
) -> None:
    """Verify /api/v1/metrics requires auth and reports telemetry, and unmigrated DB fails readiness."""
    client: TestClient = hardening_env["client"]
    assert client.get("/api/v1/metrics").status_code == 401

    auth = authenticate_client(
        client,
        hardening_env["session_factory"],
        email="metrics@example.com",
        settings=hardening_env["settings"],
    )
    assert client.get("/api/v1/agents", headers=auth["headers"]).status_code == 200

    m_resp = client.get("/api/v1/metrics", headers=auth["headers"])
    assert m_resp.status_code == 200
    data = m_resp.json()
    assert data["requests"]["total"] >= 2
    assert "auth_failures" in data["security"]
    assert "active_websocket_connections" in data["concurrency"]
    assert {"stt", "llm", "tts", "voice_turn"} == set(data["inference_stages"].keys())

    # Unmigrated empty DB fails readiness check with 503
    empty_engine = create_db_engine(f"sqlite:///{tmp_path / 'empty_unmigrated.db'}")
    empty_sf = sessionmaker(bind=empty_engine, autocommit=False, autoflush=False)

    def override_empty_db():
        db = empty_sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_empty_db
    try:
        r_not_ready = client.get("/api/v1/health/ready", headers=auth["headers"])
        assert r_not_ready.status_code == 503
        assert r_not_ready.json()["database"] == "unavailable"
    finally:
        empty_engine.dispose()
