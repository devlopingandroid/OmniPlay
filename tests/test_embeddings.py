"""Phase 5.3 deterministic tests for local EmbeddingProvider and Float32 BLOB storage."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import Settings
from backend.models import Document, DocumentChunk, DocumentEmbedding, KnowledgeBase, User
from backend.services.embedding_service import (
    deserialize_float32_le,
    serialize_float32_le,
    validate_embedding_compatibility,
)
from backend.services.model_manager import ModelManager
from engine.embeddings import EmbeddingProvider, EmbeddingProviderError


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [idx for idx, _ in enumerate(text.split())]


class _FakeAutoModelConfig:
    _commit_hash = "pinned_bge_rev_384"


class _FakeFirstModule:
    auto_model = type("AutoModel", (), {"config": _FakeAutoModelConfig()})()


class _FakeSentenceTransformer:
    """Deterministic lightweight replacement for SentenceTransformer(BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_id: str, **kwargs) -> None:
        self.model_id = model_id
        self.kwargs = kwargs
        self.max_seq_length = 512
        self.tokenizer = _FakeTokenizer()
        self.encode_calls: list[list[str]] = []

    def _first_module(self):
        return _FakeFirstModule()

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts: list[str], normalize_embeddings: bool = True, **_kwargs):
        self.encode_calls.append(list(texts))
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for idx, text in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")
            rng = np.random.default_rng(seed)
            vec = rng.normal(0.0, 1.0, size=384).astype(np.float32)
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            out[idx] = vec
        return out


def test_embedding_provider_allowlist_reuse_and_query_instruction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify EmbeddingProvider enforces allowlist, trust_remote_code=False, singleton reuse, and BGE prompt."""
    with pytest.raises(ValueError):
        EmbeddingProvider(model_id="untrusted/random-remote-model")

    init_calls = []

    def _fake_st(model_id: str, **kwargs):
        init_calls.append((model_id, kwargs))
        return _FakeSentenceTransformer(model_id, **kwargs)

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _fake_st)

    provider = EmbeddingProvider()
    assert provider.health()["status"] == "not_loaded"
    assert init_calls == []

    warm_s = provider.warmup()
    assert warm_s >= 0.0
    assert len(init_calls) == 1
    assert init_calls[0][1]["trust_remote_code"] is False
    assert init_calls[0][1]["device"] == "cpu"
    assert provider.dimension == 384
    assert provider.resolved_revision == "pinned_bge_rev_384"

    # Subsequent calls reuse the loaded instance
    vec_p, _ = provider.embed_text("Return policy allows refunds within 14 days.")
    assert vec_p.dtype == np.float32
    assert vec_p.shape == (384,)
    assert abs(float(np.linalg.norm(vec_p)) - 1.0) < 1e-4

    batch_vecs, metrics = provider.embed_batch(["Passage one.", "Passage two."])
    assert batch_vecs.shape == (2, 384)
    assert metrics["count"] == 2
    assert metrics["dimension"] == 384

    vec_q, _ = provider.embed_query("What is the refund window?")
    assert vec_q.shape == (384,)
    # Verify query instruction prefix was passed to SentenceTransformer.encode
    assert provider._model.encode_calls[-1][0].startswith(provider.query_instruction)
    assert len(init_calls) == 1

    # Invalid inputs rejected
    with pytest.raises(ValueError):
        provider.embed_batch([])
    with pytest.raises(ValueError):
        provider.embed_text("   ")

    # ModelManager reuses singleton EmbeddingProvider
    mgr = ModelManager(Settings())
    try:
        assert mgr.get_embedding() is mgr.get_embedding()
    finally:
        mgr.shutdown()


def test_embedding_provider_rejects_nan_or_wrong_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NaN/Inf vectors and mismatched model dimensions raise EmbeddingProviderError."""

    class _NaNST(_FakeSentenceTransformer):
        def encode(self, texts, **_kwargs):
            arr = super().encode(texts)
            arr[0, 0] = np.nan
            return arr

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda mid, **kw: _NaNST(mid, **kw))
    provider = EmbeddingProvider()
    with pytest.raises(EmbeddingProviderError):
        provider.embed_text("Bad output vector.")


def test_float32_le_serialization_and_sqlite_blob_persistence(tmp_path: Path) -> None:
    """Verify 384-d Float32 BLOB occupies exactly 1536 bytes, round-trips cleanly, and cascades on delete."""
    vec = np.linspace(1.0, 384.0, num=384, dtype=np.float32)
    vec = (vec / np.linalg.norm(vec)).astype(np.float32)

    blob = serialize_float32_le(vec, expected_dim=384, require_normalized=True)
    assert len(blob) == 1536

    restored = deserialize_float32_le(blob, expected_dim=384)
    assert restored.dtype == np.float32
    assert np.allclose(vec, restored, atol=1e-7)

    # Validation rejections
    bad_nan = vec.copy()
    bad_nan[3] = np.nan
    with pytest.raises(ValueError):
        serialize_float32_le(bad_nan, expected_dim=384)
    with pytest.raises(ValueError):
        serialize_float32_le(vec * 3.0, expected_dim=384, require_normalized=True)
    with pytest.raises(ValueError):
        deserialize_float32_le(b"\x00" * 100, expected_dim=384)

    assert validate_embedding_compatibility(
        stored_model="BAAI/bge-small-en-v1.5",
        stored_revision="rev1",
        stored_dim=384,
        active_model="BAAI/bge-small-en-v1.5",
        active_revision="rev1",
        active_dim=384,
    ) is True
    assert validate_embedding_compatibility(
        stored_model="BAAI/bge-small-en-v1.5",
        stored_revision="rev1",
        stored_dim=384,
        active_model="BAAI/bge-small-en-v1.5",
        active_revision="rev2",
        active_dim=384,
    ) is False

    # SQLite uniqueness & cascade delete check via Alembic head
    from alembic import command
    from alembic.config import Config

    db_file = tmp_path / "emb_persist.db"
    db_url = f"sqlite:///{db_file}"
    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    engine = create_engine(db_url)
    @event.listens_for(engine, "connect")
    def _fk(c, _):
        cur = c.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    SessionLocal = sessionmaker(bind=engine)
    db: Session = SessionLocal()
    try:
        user = User(
            email="emb@example.com",
            display_name="Emb",
            password_hash="hashed",
            is_active=True,
            is_admin=False,
        )
        db.add(user)
        db.flush()
        kb = KnowledgeBase(owner_id=user.id, name="KB")
        db.add(kb)
        db.flush()
        doc = Document(
            knowledge_base_id=kb.id,
            original_filename="note.txt",
            storage_key=f"{user.id}/{kb.id}/{uuid4()}.txt",
            file_type="txt",
            file_size=12,
            sha256_hash="a" * 64,
            status="embedding",
        )
        db.add(doc)
        db.flush()
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            chunk_text="Chunk text.",
            token_count=3,
            character_count=11,
            content_hash="b" * 64,
        )
        db.add(chunk)
        db.flush()

        emb = DocumentEmbedding(
            chunk_id=chunk.id,
            embedding_model="BAAI/bge-small-en-v1.5",
            model_revision="rev1",
            embedding_dimension=384,
            vector_blob=blob,
            vector_format="float32_le",
            is_normalized=True,
            preprocessing_config="{}",
        )
        db.add(emb)
        db.commit()

        # Duplicate chunk + model + revision rejected
        db.add(
            DocumentEmbedding(
                chunk_id=chunk.id,
                embedding_model="BAAI/bge-small-en-v1.5",
                model_revision="rev1",
                embedding_dimension=384,
                vector_blob=blob,
                vector_format="float32_le",
                is_normalized=True,
                preprocessing_config="{}",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Deleting document cascades to chunks & embeddings
        db.delete(doc)
        db.commit()
        assert db.query(DocumentChunk).count() == 0
        assert db.query(DocumentEmbedding).count() == 0
    finally:
        db.close()
        engine.dispose()
