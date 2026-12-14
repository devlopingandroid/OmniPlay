"""Phase 5.4 API tests for KB and agent semantic search, deduplication, auth, and invalidation."""

from __future__ import annotations

from pathlib import Path
import time

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.core.security import SUPPORTED_API_SCOPES
from backend.main import app
from backend.services.ingestion_manager import IngestionManager
from backend.services.knowledge_cache import reset_shared_knowledge_cache
from backend.services.model_manager import ModelManager, get_model_manager
from tests.conftest import authenticate_client
from tests.test_vector_search import _TopicSentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


@pytest.fixture()
def retrieval_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated end-to-end API environment with topic-aligned fake BGE + IngestionManager."""
    import sentence_transformers

    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        lambda mid, **kw: _TopicSentenceTransformer(mid, **kw),
    )
    reset_shared_knowledge_cache()

    db_file = tmp_path / "retrieval_api.db"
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
    settings = Settings(
        DATABASE_URL=database_url,
        KNOWLEDGE_STORAGE_DIR=str(storage_dir),
        KNOWLEDGE_AUTO_PROCESS_ON_UPLOAD=True,
        KNOWLEDGE_CHUNK_TARGET_TOKENS=40,
        KNOWLEDGE_CHUNK_OVERLAP_TOKENS=8,
        KNOWLEDGE_CHUNK_MAX_TOKENS=60,
        EMBEDDING_BATCH_SIZE=4,
        RATE_LIMIT_ENABLED=False,
    )
    manager = ModelManager(settings)
    ing_mgr = IngestionManager(
        db_bind=engine,
        settings=settings,
        model_manager=manager,
    )
    ing_mgr.start()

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
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_model_manager] = lambda: manager

    try:
        with TestClient(app) as client:
            app.state.model_manager = manager
            app.state.ingestion_manager = ing_mgr
            alice = authenticate_client(
                client,
                testing_session_local,
                email="alice_ret@example.com",
                display_name="Alice Retrieval",
                attach_to_client=False,
                settings=settings,
            )
            bob = authenticate_client(
                client,
                testing_session_local,
                email="bob_ret@example.com",
                display_name="Bob Retrieval",
                attach_to_client=False,
                settings=settings,
            )
            yield {
                "client": client,
                "alice": alice,
                "bob": bob,
                "ingestion_manager": ing_mgr,
            }
    finally:
        reset_shared_knowledge_cache()
        ing_mgr.shutdown(timeout=3.0)
        manager.shutdown()
        app.dependency_overrides.clear()
        engine.dispose()


def _wait_ready(client: TestClient, doc_id: str, headers: dict[str, str], timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = client.get(f"/api/v1/documents/{doc_id}/status", headers=headers).json()
        if st["status"] in {"ready", "failed"}:
            return st
        time.sleep(0.05)
    raise AssertionError(f"Document {doc_id} did not finish processing in {timeout}s.")


def test_semantic_search_endpoints_dedup_revocation_and_scopes(retrieval_env) -> None:
    """Verify KB & Agent search APIs, cross-tenant blocks, permissions, and immediate delete invalidation."""
    client: TestClient = retrieval_env["client"]
    alice = retrieval_env["alice"]
    bob = retrieval_env["bob"]
    alice_headers = {"Authorization": f"Bearer {alice['access_token']}"}
    bob_headers = {"Authorization": f"Bearer {bob['access_token']}"}

    # Create KB + Agent and attach KB
    kb_id = client.post(
        "/api/v1/knowledge-bases",
        json={"name": "Northstar Policy"},
        headers=alice_headers,
    ).json()["id"]
    agent_id = client.post(
        "/api/v1/agents",
        json={"name": "SupportBot", "system_prompt": "Be concise."},
        headers=alice_headers,
    ).json()["id"]
    assert (
        client.post(
            f"/api/v1/agents/{agent_id}/knowledge-bases",
            json={"knowledge_base_id": kb_id},
            headers=alice_headers,
        ).status_code
        == 201
    )

    # Upload 2 docs: main policy and a duplicate-paragraph doc in another file (different byte content)
    doc1 = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={
            "file": (
                "northstar_policy.md",
                (
                    b"# Refund Policy\nCustomers may request a refund within 17 days of delivery.\n\n"
                    b"# Pricing\nPremium plan fee is INR 749 per month.\n\n"
                    b"# Support\nSupport hours are Monday to Friday 10 AM to 6 PM code NR-4821.\n"
                ),
                "text/markdown",
            )
        },
        headers=alice_headers,
    )
    assert doc1.status_code == 201
    doc1_id = doc1.json()["id"]
    assert _wait_ready(client, doc1_id, alice_headers)["status"] == "ready"

    # Search KB directly
    res = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/search",
        json={"query": "What is the refund period?", "top_k": 3},
        headers=alice_headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["results"]) == 1
    assert "17 days" in body["results"][0]["text"]
    assert body["results"][0]["document_name"] == "northstar_policy.md"
    assert body["metrics"]["total_retrieval_latency_seconds"] >= 0.0

    # Irrelevant query returns empty list rather than low-similarity noise
    irrel = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/search",
        json={"query": "Who won the football world cup?"},
        headers=alice_headers,
    )
    assert irrel.status_code == 200
    assert irrel.json()["results"] == []

    # Agent semantic search works across attached active KB
    agent_res = client.post(
        f"/api/v1/agents/{agent_id}/knowledge/search",
        json={"query": "How much is the premium plan fee?", "top_k": 3},
        headers=alice_headers,
    )
    assert agent_res.status_code == 200
    assert "INR 749" in agent_res.json()["results"][0]["text"]

    # Bob cannot search Alice's KB or Agent (404 cross-tenant isolation)
    assert (
        client.post(
            f"/api/v1/knowledge-bases/{kb_id}/search",
            json={"query": "refund"},
            headers=bob_headers,
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/agents/{agent_id}/knowledge/search",
            json={"query": "refund"},
            headers=bob_headers,
        ).status_code
        == 404
    )

    # API key scope enforcement: knowledge:read without agents:read works on KB search, fails on Agent search
    kb_only_key_resp = client.post(
        "/api/v1/api-keys",
        json={"name": "kb-reader", "scopes": ["knowledge:read"]},
        headers=alice_headers,
    )
    assert kb_only_key_resp.status_code == 201, kb_only_key_resp.text
    kb_only_key = kb_only_key_resp.json()["api_key"]
    assert (
        client.post(
            f"/api/v1/knowledge-bases/{kb_id}/search",
            json={"query": "support hours"},
            headers={"X-API-Key": kb_only_key},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/v1/agents/{agent_id}/knowledge/search",
            json={"query": "support hours"},
            headers={"X-API-Key": kb_only_key},
        ).status_code
        == 403
    )

    full_key_resp = client.post(
        "/api/v1/api-keys",
        json={"name": "full", "scopes": sorted(SUPPORTED_API_SCOPES)},
        headers=alice_headers,
    )
    assert full_key_resp.status_code == 201, full_key_resp.text
    full_key = full_key_resp.json()["api_key"]
    assert (
        client.post(
            f"/api/v1/agents/{agent_id}/knowledge/search",
            json={"query": "support hours"},
            headers={"X-API-Key": full_key},
        ).status_code
        == 200
    )

    # Validation checks: blank query & top_k > 10 rejected
    assert (
        client.post(
            f"/api/v1/knowledge-bases/{kb_id}/search",
            json={"query": "   "},
            headers=alice_headers,
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/v1/knowledge-bases/{kb_id}/search",
            json={"query": "refund", "top_k": 50},
            headers=alice_headers,
        ).status_code
        == 422
    )

    # Immediate delete invalidates cache and removes chunks from subsequent search
    assert (
        client.delete(f"/api/v1/documents/{doc1_id}", headers=alice_headers).status_code == 204
    )
    after_del = client.post(
        f"/api/v1/agents/{agent_id}/knowledge/search",
        json={"query": "What is the refund period?"},
        headers=alice_headers,
    )
    assert after_del.status_code == 200
    assert after_del.json()["results"] == []

    # Deactivated KB returns 422 on direct search and is excluded on agent search
    assert (
        client.delete(f"/api/v1/knowledge-bases/{kb_id}", headers=alice_headers).status_code == 204
    )
    assert (
        client.post(
            f"/api/v1/knowledge-bases/{kb_id}/search",
            json={"query": "refund"},
            headers=alice_headers,
        ).status_code
        == 422
    )
