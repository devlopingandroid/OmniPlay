"""Phase 5.1 deterministic tests for Knowledge Base CRUD, agent associations, and permissions."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event

from backend.core.security import SUPPORTED_API_SCOPES
from backend.models.api_key import APIKey
from backend.services.api_key_service import create_api_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def test_knowledge_base_crud_pagination_search_and_deactivation(kb_env) -> None:
    """Verify KB create, pagination, search, update, reversible delete, and reactivation."""
    client: TestClient = kb_env["client"]

    # Validation rejections
    assert client.post("/api/v1/knowledge-bases", json={"name": "   "}).status_code == 422

    kb1 = client.post(
        "/api/v1/knowledge-bases",
        json={"name": "HR Policies", "description": "Company leave and benefits."},
    )
    assert kb1.status_code == 201
    kb1_data = kb1.json()
    assert kb1_data["name"] == "HR Policies"
    assert kb1_data["is_active"] is True

    kb2 = client.post("/api/v1/knowledge-bases", json={"name": "Product FAQ"})
    assert kb2.status_code == 201
    kb3 = client.post("/api/v1/knowledge-bases", json={"name": "Engineering Runbook"})
    assert kb3.status_code == 201

    # Search & pagination
    search_resp = client.get("/api/v1/knowledge-bases?search=FAQ")
    assert search_resp.status_code == 200
    assert search_resp.json()["total"] == 1
    assert search_resp.json()["items"][0]["id"] == kb2.json()["id"]

    page1 = client.get("/api/v1/knowledge-bases?limit=2&offset=0").json()
    page2 = client.get("/api/v1/knowledge-bases?limit=2&offset=2").json()
    assert page1["total"] == 3
    assert len(page1["items"]) == 2
    assert len(page2["items"]) == 1

    # Patch update
    patch_resp = client.patch(
        f"/api/v1/knowledge-bases/{kb1_data['id']}",
        json={"description": "Updated benefits handbook."},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["description"] == "Updated benefits handbook."

    # Null name rejected
    assert (
        client.patch(f"/api/v1/knowledge-bases/{kb1_data['id']}", json={"name": None}).status_code
        == 422
    )

    # Reversible delete -> deactivated, still retrievable by ID, hidden from active list
    del_resp = client.delete(f"/api/v1/knowledge-bases/{kb1_data['id']}")
    assert del_resp.status_code == 204
    assert client.delete(f"/api/v1/knowledge-bases/{kb1_data['id']}").status_code == 204
    assert client.get("/api/v1/knowledge-bases").json()["total"] == 2
    assert client.get("/api/v1/knowledge-bases?include_inactive=true").json()["total"] == 3

    fetched = client.get(f"/api/v1/knowledge-bases/{kb1_data['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["is_active"] is False

    # Reactivate cleanly
    react = client.patch(
        f"/api/v1/knowledge-bases/{kb1_data['id']}",
        json={"is_active": True},
    )
    assert react.status_code == 200
    assert react.json()["is_active"] is True


def test_knowledge_base_ownership_isolation_and_agent_associations(kb_env) -> None:
    """Verify cross-user KB/agent associations and duplicate links are blocked."""
    client: TestClient = kb_env["client"]
    bob_headers = kb_env["bob"]["headers"]

    alice_kb = client.post("/api/v1/knowledge-bases", json={"name": "Alice Docs"}).json()
    alice_kb2 = client.post("/api/v1/knowledge-bases", json={"name": "Alice Policy"}).json()
    alice_agent = client.post(
        "/api/v1/agents",
        json={"name": "Alice Agent", "system_prompt": "Helpful assistant."},
    ).json()

    bob_kb = client.post(
        "/api/v1/knowledge-bases",
        json={"name": "Bob Docs"},
        headers=bob_headers,
    ).json()
    bob_agent = client.post(
        "/api/v1/agents",
        json={"name": "Bob Agent", "system_prompt": "Helpful assistant."},
        headers=bob_headers,
    ).json()

    # Cross-user KB reads/updates/deletes rejected with 404
    assert client.get(f"/api/v1/knowledge-bases/{bob_kb['id']}").status_code == 404
    assert (
        client.patch(
            f"/api/v1/knowledge-bases/{bob_kb['id']}",
            json={"name": "Hijack"},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/knowledge-bases/{bob_kb['id']}").status_code == 404

    # Cross-user association rejected (Alice agent + Bob KB, Bob agent + Alice KB)
    assert (
        client.post(
            f"/api/v1/agents/{alice_agent['id']}/knowledge-bases",
            json={"knowledge_base_id": bob_kb["id"]},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/agents/{bob_agent['id']}/knowledge-bases",
            json={"knowledge_base_id": alice_kb["id"]},
        ).status_code
        == 404
    )

    # Same-owner many-to-many works and prevents duplicates
    att1 = client.post(
        f"/api/v1/agents/{alice_agent['id']}/knowledge-bases",
        json={"knowledge_base_id": alice_kb["id"]},
    )
    assert att1.status_code == 201
    dup = client.post(
        f"/api/v1/agents/{alice_agent['id']}/knowledge-bases",
        json={"knowledge_base_id": alice_kb["id"]},
    )
    assert dup.status_code == 409

    # Multi-KB attach
    assert (
        client.post(
            f"/api/v1/agents/{alice_agent['id']}/knowledge-bases",
            json={"knowledge_base_id": alice_kb2["id"]},
        ).status_code
        == 201
    )
    listed = client.get(f"/api/v1/agents/{alice_agent['id']}/knowledge-bases").json()
    assert listed["total"] == 2
    assert {item["id"] for item in listed["items"]} == {alice_kb["id"], alice_kb2["id"]}

    # Inactive KB cannot be attached
    client.delete(f"/api/v1/knowledge-bases/{alice_kb['id']}")
    alice_agent2 = client.post(
        "/api/v1/agents",
        json={"name": "Alice Agent 2", "system_prompt": "Helpful assistant."},
    ).json()
    assert (
        client.post(
            f"/api/v1/agents/{alice_agent2['id']}/knowledge-bases",
            json={"knowledge_base_id": alice_kb["id"]},
        ).status_code
        == 422
    )

    # Detach succeeds cleanly and second detach returns 404
    assert (
        client.delete(
            f"/api/v1/agents/{alice_agent['id']}/knowledge-bases/{alice_kb2['id']}"
        ).status_code
        == 204
    )
    assert (
        client.delete(
            f"/api/v1/agents/{alice_agent['id']}/knowledge-bases/{alice_kb2['id']}"
        ).status_code
        == 404
    )


def test_knowledge_api_key_scopes_and_legacy_key_non_elevation(kb_env) -> None:
    """Verify knowledge:read/write scopes and ensure older keys gain no new knowledge permissions."""
    client: TestClient = kb_env["client"]
    session_factory = kb_env["session_factory"]
    alice_id = kb_env["alice"]["user"].id

    assert {"knowledge:read", "knowledge:write"} <= SUPPORTED_API_SCOPES

    with session_factory() as db:
        legacy_row, legacy_raw = create_api_key(
            db,
            user_id=alice_id,
            name="Pre-Phase5 Key",
            scopes=["agents:read", "agents:write", "sessions:read", "inference:execute"],
        )
        read_only_row, read_only_raw = create_api_key(
            db,
            user_id=alice_id,
            name="KB Read Key",
            scopes=["agents:read", "knowledge:read"],
        )
        full_row, full_raw = create_api_key(
            db,
            user_id=alice_id,
            name="KB Full Key",
            scopes=["agents:write", "knowledge:read", "knowledge:write"],
        )
        # Verify persisted scopes never gain knowledge:* for legacy key
        refetched_legacy = db.get(APIKey, legacy_row.id)
        assert refetched_legacy is not None
        assert "knowledge" not in refetched_legacy.scopes
        assert read_only_row and full_row

    # Pre-Phase 5 agent before switching client auth header off JWT
    agent = client.post(
        "/api/v1/agents",
        json={"name": "Scoped Agent", "system_prompt": "Helpful."},
    ).json()

    # Clear default JWT Bearer header so X-API-Key is evaluated cleanly
    client.headers.pop("Authorization", None)

    # Legacy pre-Phase5 key blocked from knowledge endpoints
    assert (
        client.get(
            "/api/v1/knowledge-bases",
            headers={"Authorization": f"ApiKey {legacy_raw}"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/knowledge-bases",
            json={"name": "Blocked"},
            headers={"Authorization": f"ApiKey {legacy_raw}"},
        ).status_code
        == 403
    )

    # Full key creates KB; read-only key reads but cannot write
    created = client.post(
        "/api/v1/knowledge-bases",
        json={"name": "Scoped KB"},
        headers={"X-API-Key": full_raw},
    )
    assert created.status_code == 201
    assert (
        client.get(
            "/api/v1/knowledge-bases",
            headers={"X-API-Key": read_only_raw},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/knowledge-bases",
            json={"name": "Denied"},
            headers={"X-API-Key": read_only_raw},
        ).status_code
        == 403
    )

    # Attaching KB requires both agents:write and knowledge:read
    assert (
        client.post(
            f"/api/v1/agents/{agent['id']}/knowledge-bases",
            json={"knowledge_base_id": created.json()["id"]},
            headers={"X-API-Key": read_only_raw},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/v1/agents/{agent['id']}/knowledge-bases",
            json={"knowledge_base_id": created.json()["id"]},
            headers={"X-API-Key": full_raw},
        ).status_code
        == 201
    )


def test_migration_preserves_existing_rows_on_phase5_upgrade(tmp_path: Path) -> None:
    """Verify upgrading pre-Phase5 DB (cae679a99cf2 -> head) preserves existing agents."""
    db_file = tmp_path / "upgrade_test.db"
    db_url = f"sqlite:///{db_file}"
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "cae679a99cf2")

    engine = create_engine(db_url)
    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    with engine.begin() as conn:
        agent_id = uuid4().hex
        conn.exec_driver_sql(
            "INSERT INTO agents (id, name, system_prompt, llm_model, stt_model, tts_model, voice, language, temperature, max_tokens, is_active, created_at, updated_at, stt_beam_size, tts_runtime, model_profile) "
            f"VALUES ('{agent_id}', 'Legacy Agent', 'Prompt', 'qwen3:1.7b', 'base.en', 'hexgrad/Kokoro-82M', 'af_heart', 'en', 0.3, 60, 1, '2026-12-12 00:00:00', '2026-12-12 00:00:00', 1, 'onnx', 'fast')"
        )
    engine.dispose()

    command.upgrade(cfg, "head")
    engine2 = create_engine(db_url)
    with engine2.connect() as conn:
        row = conn.exec_driver_sql("SELECT name, stt_model FROM agents").fetchone()
        assert row == ("Legacy Agent", "base.en")
    engine2.dispose()
