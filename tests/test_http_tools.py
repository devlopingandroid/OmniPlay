"""Phase 5.7 tests for encrypted credentials, key rotation, SSRF defenses, webhooks, and timeouts."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import hashlib
import json
from pathlib import Path
import socket
import threading
import time
from uuid import UUID

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.models.tool_credential import ToolCredential
from backend.services.credential_service import (
    CredentialConfigurationError,
    CredentialRevokedError,
    resolve_credential_headers,
)
from backend.services.http_tool_service import (
    HttpToolConfigError,
    HttpToolExecutionError,
    HttpToolUnknownOutcomeError,
    SSRFSecurityError,
    execute_http_or_webhook_tool,
    validate_and_pin_destination,
    validate_http_execution_config,
)
from backend.services.model_manager import ModelManager, get_model_manager
from tests.conftest import authenticate_client, upgrade_temp_db


def _make_settings(db_url: str, **overrides) -> Settings:
    defaults = {
        "DATABASE_URL": db_url,
        "RATE_LIMIT_ENABLED": False,
        "JWT_SECRET_KEY": "j" * 48,
        "CREDENTIAL_ENCRYPTION_KEY": Fernet.generate_key().decode("ascii"),
        "HTTP_TOOLS_REQUIRE_HTTPS": True,
        "HTTP_TOOLS_ALLOW_HOSTS": ["api.example.com"],
        "HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS": [],
        "HTTP_TOOLS_ALLOWED_PORTS": [443],
        "HTTP_TOOLS_ALLOW_REDIRECTS": False,
        "HTTP_TOOLS_MAX_RESPONSE_BYTES": 2048,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_credential_encryption_fail_closed_masking_and_rotation(tmp_path: Path) -> None:
    """Missing/equal encryption keys fail closed; ciphertext != secret; MultiFernet rotation works."""
    db_file = tmp_path / "cred.db"
    db_url = f"sqlite:///{db_file}"
    upgrade_temp_db(db_url)
    engine = create_db_engine(db_url)
    sf = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    # 1. Fail-closed when CREDENTIAL_ENCRYPTION_KEY is missing or equal to JWT_SECRET_KEY
    empty_settings = _make_settings(db_url, CREDENTIAL_ENCRYPTION_KEY="")
    same_key = Fernet.generate_key().decode("ascii")
    equal_settings = _make_settings(
        db_url, JWT_SECRET_KEY=same_key, CREDENTIAL_ENCRYPTION_KEY=same_key
    )

    def _override_db():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: empty_settings
    app.dependency_overrides[get_model_manager] = lambda: ModelManager(empty_settings)

    with TestClient(app) as client:
        alice = authenticate_client(
            client, sf, email="c@example.com", password="Password123!", settings=empty_settings
        )
        r_empty = client.post(
            "/api/v1/credentials",
            headers=alice["headers"],
            json={"name": "unconfigured", "credential_type": "bearer", "secret": "sk-123456"},
        )
        assert r_empty.status_code == 503

    app.dependency_overrides.clear()

    # Check direct CredentialConfigurationError on JWT key reuse
    from backend.schemas.tool_credential import ToolCredentialCreate
    from backend.services.credential_service import create_credential

    with sf() as db:
        with pytest.raises(CredentialConfigurationError):
            create_credential(
                db,
                owner_id=alice["user"].id,
                payload=ToolCredentialCreate(
                    name="same_jwt_fail", credential_type="bearer", secret="sec-123"
                ),
                settings=equal_settings,
            )

    # 2. Normal encrypted creation, masking, rotation (new primary key, old key secondary), and revocation
    key_v1 = Fernet.generate_key().decode("ascii")
    key_v2 = Fernet.generate_key().decode("ascii")
    s_v1 = _make_settings(db_url, CREDENTIAL_ENCRYPTION_KEY=key_v1, CREDENTIAL_ENCRYPTION_KEY_VERSION=1)
    s_v2 = _make_settings(
        db_url,
        CREDENTIAL_ENCRYPTION_KEY=f"{key_v2},{key_v1}",
        CREDENTIAL_ENCRYPTION_KEY_VERSION=2,
    )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: s_v1
    app.dependency_overrides[get_model_manager] = lambda: ModelManager(s_v1)

    with TestClient(app) as client:
        auth = authenticate_client(
            client, sf, email="rot@example.com", password="Password123!", settings=s_v1
        )
        created = client.post(
            "/api/v1/credentials",
            headers=auth["headers"],
            json={
                "name": "northstar_api",
                "credential_type": "bearer",
                "secret": "ns_live_secret_9876",
            },
        )
        assert created.status_code == 201
        body = created.json()
        assert body["secret_mask"] == "****9876"
        assert "ns_live_secret" not in json.dumps(body)

        with sf() as db:
            row = db.scalar(select(ToolCredential).where(ToolCredential.id == UUID(body["id"])))
            assert row is not None
            assert "ns_live_secret_9876" not in row.encrypted_secret

            # Decrypt with rotated MultiFernet settings (key_v2 primary, key_v1 fallback)
            hdrs, raw_secret = resolve_credential_headers(
                db,
                credential_id=UUID(body["id"]),
                owner_id=auth["user"].id,
                settings=s_v2,
            )
            assert raw_secret == "ns_live_secret_9876"
            assert hdrs["Authorization"] == "Bearer ns_live_secret_9876"

        # Revoke credential via PATCH is_active=False and ensure runtime resolution refuses it
        assert (
            client.patch(
                f"/api/v1/credentials/{body['id']}",
                headers=auth["headers"],
                json={"is_active": False},
            ).status_code
            == 200
        )
        with sf() as db:
            with pytest.raises(CredentialRevokedError):
                resolve_credential_headers(
                    db,
                    credential_id=UUID(body["id"]),
                    owner_id=auth["user"].id,
                    settings=s_v2,
                )

        assert client.delete(f"/api/v1/credentials/{body['id']}", headers=auth["headers"]).status_code == 204

    app.dependency_overrides.clear()
    engine.dispose()


def test_ssrf_allowlist_private_ip_metadata_and_dns_rebinding_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSRF guards reject unapproved hosts, HTTP, metadata, loopback, private IPs, and DNS private resolution."""
    settings = _make_settings(f"sqlite:///{tmp_path / 'ssrf.db'}")

    for bad_url in (
        "https://evil.example.org",
        "http://api.example.com",
        "https://127.0.0.1",
        "https://169.254.169.254",
        "https://localhost",
        "https://api.example.com:8443",
        "https://user:pass@api.example.com",
    ):
        with pytest.raises(SSRFSecurityError):
            validate_and_pin_destination(bad_url, settings)

    # DNS resolution returning private IP for an allowlisted hostname must be blocked
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))],
    )
    with pytest.raises(SSRFSecurityError):
        validate_and_pin_destination("https://api.example.com", settings)

    # Public IP passes
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )
    pinned = validate_and_pin_destination("https://api.example.com", settings)
    assert pinned.pinned_ip == "93.184.216.34"

    # Hardcoded Authorization header inside static_headers rejected
    with pytest.raises(HttpToolConfigError):
        validate_http_execution_config(
            {
                "method": "GET",
                "base_url": "https://api.example.com",
                "path": "/orders/{order_id}",
                "static_headers": {"Authorization": "Bearer hardcoded"},
            },
            tool_type="http",
            risk_classification="read_only",
            requires_confirmation=False,
            settings=settings,
        )


def test_real_local_http_and_webhook_tools_redirects_oversized_and_timeouts(tmp_path: Path) -> None:
    """Exercise HTTP GET/POST, path/header injection blocking, redirects, size limits, HMAC, and unknown_outcome."""
    captured_requests: list[dict] = []

    class _MockApiHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path.startswith("/orders/NS-101"):
                body = json.dumps({"order_id": "NS-101", "status": "shipped"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/redirect"):
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()
            elif self.path.startswith("/huge"):
                body = json.dumps({"blob": "x" * 5000}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length)
            if self.path.startswith("/slow"):
                time.sleep(1.2)
            captured_requests.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "idempotency": self.headers.get("Idempotency-Key"),
                    "ts": self.headers.get("X-OmniPlay-Timestamp"),
                    "sig": self.headers.get("X-OmniPlay-Signature-256"),
                    "body": raw.decode("utf-8"),
                }
            )
            resp_body = json.dumps({"accepted": True, "booking_id": "BK-555"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockApiHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    db_file = tmp_path / "http_exec.db"
    db_url = f"sqlite:///{db_file}"
    upgrade_temp_db(db_url)
    settings = _make_settings(
        db_url,
        HTTP_TOOLS_REQUIRE_HTTPS=False,
        HTTP_TOOLS_ALLOW_HOSTS=["127.0.0.1"],
        HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS=["127.0.0.1"],
        HTTP_TOOLS_ALLOWED_PORTS=[port],
        HTTP_TOOLS_MAX_RESPONSE_BYTES=1024,
    )
    engine = create_db_engine(db_url)
    sf = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    def _override_db():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_model_manager] = lambda: ModelManager(settings)

    try:
        with TestClient(app) as client:
            auth = authenticate_client(
                client, sf, email="httpu@example.com", password="Password123!", settings=settings
            )
            owner_id = auth["user"].id
            bearer_id = UUID(
                client.post(
                    "/api/v1/credentials",
                    headers=auth["headers"],
                    json={"name": "b_tok", "credential_type": "bearer", "secret": "tok_dev_1"},
                ).json()["id"]
            )
            hmac_id = UUID(
                client.post(
                    "/api/v1/credentials",
                    headers=auth["headers"],
                    json={"name": "w_hmac", "credential_type": "api_key", "header_name": "X-Webhook-Key", "secret": "wh_sec_1"},
                ).json()["id"]
            )

        base_url = f"http://127.0.0.1:{port}"
        with sf() as db:
            # 1. Clean GET
            out_get = execute_http_or_webhook_tool(
                db=db,
                owner_id=owner_id,
                execution_config={"method": "GET", "base_url": base_url, "path": "/orders/{order_id}"},
                validated_args={"order_id": "NS-101"},
                credential_id=bearer_id,
                risk_classification="read_only",
                timeout_seconds=3.0,
                idempotency_key=None,
                settings=settings,
            )
            assert out_get["data"]["status"] == "shipped"

            # 2. Path traversal attempt inside parameter rejected BEFORE request
            with pytest.raises(HttpToolExecutionError):
                execute_http_or_webhook_tool(
                    db=db,
                    owner_id=owner_id,
                    execution_config={"method": "GET", "base_url": base_url, "path": "/orders/{order_id}"},
                    validated_args={"order_id": "../admin"},
                    credential_id=None,
                    risk_classification="read_only",
                    timeout_seconds=3.0,
                    idempotency_key=None,
                    settings=settings,
                )

            # 3. Redirect response NOT followed (blocked strictly by SSRF guard)
            with pytest.raises(SSRFSecurityError):
                execute_http_or_webhook_tool(
                    db=db,
                    owner_id=owner_id,
                    execution_config={"method": "GET", "base_url": base_url, "path": "/redirect"},
                    validated_args={},
                    credential_id=None,
                    risk_classification="read_only",
                    timeout_seconds=3.0,
                    idempotency_key=None,
                    settings=settings,
                )

            # 4. Oversized payload capped cleanly
            with pytest.raises(HttpToolExecutionError):
                execute_http_or_webhook_tool(
                    db=db,
                    owner_id=owner_id,
                    execution_config={
                        "method": "GET",
                        "base_url": base_url,
                        "path": "/huge",
                        "max_response_bytes": 512,
                    },
                    validated_args={},
                    credential_id=None,
                    risk_classification="read_only",
                    timeout_seconds=3.0,
                    idempotency_key=None,
                    settings=settings,
                )

            # 5. Webhook POST with HMAC signature + Idempotency-Key
            out_wh = execute_http_or_webhook_tool(
                db=db,
                owner_id=owner_id,
                execution_config={
                    "method": "POST",
                    "base_url": base_url,
                    "path": "/appointments",
                    "hmac_sign": True,
                },
                validated_args={"customer": "Aarav", "date": "2026-12-15"},
                credential_id=hmac_id,
                risk_classification="side_effect",
                timeout_seconds=3.0,
                idempotency_key="idem-123",
                settings=settings,
            )
            assert out_wh["data"]["booking_id"] == "BK-555"
            wh_req = captured_requests[-1]
            assert wh_req["idempotency"] == "idem-123"
            signed_msg = f"{wh_req['ts']}.{wh_req['body']}".encode("utf-8")
            expected_sig = "sha256=" + hmac.new(
                b"wh_sec_1", signed_msg, hashlib.sha256
            ).hexdigest()
            assert wh_req["sig"] == expected_sig

            # 6. Side-effect timeout raises HttpToolUnknownOutcomeError (never retried!)
            with pytest.raises(HttpToolUnknownOutcomeError):
                execute_http_or_webhook_tool(
                    db=db,
                    owner_id=owner_id,
                    execution_config={"method": "POST", "base_url": base_url, "path": "/slow"},
                    validated_args={"customer": "Aarav"},
                    credential_id=bearer_id,
                    risk_classification="side_effect",
                    timeout_seconds=0.3,
                    idempotency_key="idem-slow",
                    settings=settings,
                )
    finally:
        server.shutdown()
        app.dependency_overrides.clear()
        engine.dispose()
