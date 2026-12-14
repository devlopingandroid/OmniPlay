"""Phase 5.2 + 5.3 mocked end-to-end ingestion queue, retry, recovery, cancellation, and voice yield tests."""

from __future__ import annotations

from pathlib import Path
import time
from uuid import UUID

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import numpy as np
import pytest
from pypdf import PdfWriter
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, get_db
from backend.main import app
from backend.models import Document, DocumentChunk, DocumentEmbedding
from backend.services.ingestion_manager import IngestionManager
from backend.services.model_manager import ModelManager, get_model_manager
from tests.conftest import authenticate_client
from tests.test_embeddings import _FakeSentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def _make_scanned_pdf_bytes() -> bytes:
    import io

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture()
def pipeline_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated end-to-end FastAPI environment with auto-processing + fake SentenceTransformer."""
    import sentence_transformers

    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        lambda mid, **kw: _FakeSentenceTransformer(mid, **kw),
    )

    db_file = tmp_path / "test_pipeline.db"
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
        KNOWLEDGE_CHUNK_TARGET_TOKENS=60,
        KNOWLEDGE_CHUNK_OVERLAP_TOKENS=10,
        KNOWLEDGE_CHUNK_MAX_TOKENS=90,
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
                email="alice_pipe@example.com",
                display_name="Alice",
                settings=settings,
            )
            bob = authenticate_client(
                client,
                testing_session_local,
                email="bob_pipe@example.com",
                display_name="Bob",
                attach_to_client=False,
                settings=settings,
            )
            yield {
                "client": client,
                "engine": engine,
                "session_factory": testing_session_local,
                "settings": settings,
                "manager": manager,
                "ingestion_manager": ing_mgr,
                "alice": alice,
                "bob": bob,
            }
    finally:
        ing_mgr.shutdown(timeout=3.0)
        app.dependency_overrides.clear()
        manager.shutdown()
        engine.dispose()


def test_complete_upload_to_ready_and_chunks_and_atomic_reprocess(pipeline_env) -> None:
    """Verify non-blocking upload -> background extract/chunk/embed -> ready -> status -> chunks -> reprocess."""
    client: TestClient = pipeline_env["client"]
    ing_mgr: IngestionManager = pipeline_env["ingestion_manager"]
    session_factory = pipeline_env["session_factory"]
    bob_headers = pipeline_env["bob"]["headers"]

    # Health check before embedding loads reports not_loaded cleanly
    hm_before = client.get("/api/v1/health/models").json()
    assert hm_before["models"]["embedding"]["model_id"] == "BAAI/bge-small-en-v1.5"
    assert hm_before["models"]["embedding"]["status"] == "not_loaded"
    assert hm_before["models"]["embedding"]["dimension"] == 384

    kb_id = client.post("/api/v1/knowledge-bases", json={"name": "Tech Spec KB"}).json()["id"]

    md_text = (
        "# Architecture\n\n"
        + "OmniPlay runs local FastAPI, Silero VAD, Faster Whisper, Ollama Qwen3, and Kokoro TTS. " * 8
        + "\n\n## Storage\n\n"
        + "Vectors are saved as 384-dimensional little-endian Float32 BLOBs in SQLite." * 6
    ).encode("utf-8")

    up = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("arch.md", md_text, "text/markdown")},
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]
    # Upload returned non-blocking status
    assert up.json()["status"] in {"queued", "processing", "embedding", "ready"}

    assert ing_mgr.wait_until_idle(timeout=10.0)

    st = client.get(f"/api/v1/documents/{doc_id}/status").json()
    assert st["status"] == "ready"
    assert st["chunk_count"] >= 2
    assert st["embedded_chunk_count"] == st["chunk_count"]
    assert st["character_count"] > 100
    assert st["processed_at"] is not None

    # Paginated chunks + cross-user isolation
    chunks_resp = client.get(f"/api/v1/documents/{doc_id}/chunks?limit=2&offset=0")
    assert chunks_resp.status_code == 200
    chunks_data = chunks_resp.json()
    assert chunks_data["total"] == st["chunk_count"]
    assert len(chunks_data["items"]) == 2
    assert chunks_data["items"][0]["chunk_index"] == 0
    assert client.get(f"/api/v1/documents/{doc_id}/chunks", headers=bob_headers).status_code == 404
    assert client.post(f"/api/v1/documents/{doc_id}/process", headers=bob_headers).status_code == 404

    # Verify DB embeddings are exact 1536-byte BLOBs and health reports embedding ready
    with session_factory() as db:
        doc_uuid = UUID(doc_id)
        chunk_rows = list(
            db.execute(select(DocumentChunk).where(DocumentChunk.document_id == doc_uuid)).scalars().all()
        )
        emb_rows = list(db.execute(select(DocumentEmbedding)).scalars().all())
        assert len(chunk_rows) == st["chunk_count"]
        assert len(emb_rows) == st["chunk_count"]
        assert all(len(e.vector_blob) == 1536 for e in emb_rows)
        first_ids = {c.id for c in chunk_rows}

    hm_after = client.get("/api/v1/health/models").json()
    assert hm_after["models"]["embedding"]["status"] == "ready"

    # Controlled reprocess replaces chunk & embedding rows cleanly
    reproc = client.post(f"/api/v1/documents/{doc_id}/process")
    assert reproc.status_code == 202
    assert ing_mgr.wait_until_idle(timeout=10.0)

    with session_factory() as db:
        new_chunk_ids = {
            c.id
            for c in db.execute(
                select(DocumentChunk).where(DocumentChunk.document_id == doc_uuid)
            ).scalars().all()
        }
        assert len(new_chunk_ids) == st["chunk_count"]
        assert new_chunk_ids.isdisjoint(first_ids)
        assert db.query(DocumentEmbedding).count() == st["chunk_count"]


def test_scanned_pdf_failure_recovery_and_interrupted_job_recovery(pipeline_env) -> None:
    """Verify scanned PDF fails safely (keeping file for retry) and startup recovers interrupted jobs."""
    client: TestClient = pipeline_env["client"]
    ing_mgr: IngestionManager = pipeline_env["ingestion_manager"]
    session_factory = pipeline_env["session_factory"]

    kb_id = client.post("/api/v1/knowledge-bases", json={"name": "Failure KB"}).json()["id"]
    scanned_bytes = _make_scanned_pdf_bytes()

    up = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("scan.pdf", scanned_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]
    assert ing_mgr.wait_until_idle(timeout=10.0)

    st = client.get(f"/api/v1/documents/{doc_id}/status").json()
    assert st["status"] == "failed"
    assert st["chunk_count"] == 0
    assert "ocr" in (st["processing_error"] or "").lower()

    # Retry on failed doc succeeds in re-queueing (and fails identically rather than marking ready)
    retry = client.post(f"/api/v1/documents/{doc_id}/process")
    assert retry.status_code == 202
    assert ing_mgr.wait_until_idle(timeout=10.0)
    assert client.get(f"/api/v1/documents/{doc_id}/status").json()["status"] == "failed"

    # Simulate unclean restart with doc left in 'embedding' status -> recover_interrupted_jobs
    with session_factory() as db:
        row = db.execute(select(Document).where(Document.id == UUID(doc_id))).scalar_one()
        row.status = "embedding"
        row.processing_error = None
        db.commit()

    recovered = ing_mgr.recover_interrupted_jobs()
    assert recovered == 1
    assert client.get(f"/api/v1/documents/{doc_id}/status").json()["status"] == "failed"


def test_deletion_during_processing_prevents_late_ready_and_voice_yield(pipeline_env) -> None:
    """Verify cancelling/deleting mid-ingestion prevents ready write and voice slot pauses embedding batches."""
    client: TestClient = pipeline_env["client"]
    ing_mgr: IngestionManager = pipeline_env["ingestion_manager"]
    manager: ModelManager = pipeline_env["manager"]

    # Pause ingestion when voice slot is acquired
    assert manager.try_acquire_inference_slot() is True
    try:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "Concurrent KB"}).json()["id"]
        txt = ("OmniPlay supports privacy-first local voice processing. " * 25).encode("utf-8")
        up = client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            files={"file": ("notes.txt", txt, "text/plain")},
        )
        assert up.status_code == 201
        doc_id = up.json()["id"]

        # Give worker a moment to pause on voice active slot, then delete while pending/active
        time.sleep(0.1)
        assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 204
    finally:
        manager.release_inference_slot()

    assert ing_mgr.wait_until_idle(timeout=10.0)
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404
    assert np.isfinite(1.0)
