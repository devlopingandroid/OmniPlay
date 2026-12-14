"""Phase 5.4 deterministic unit tests for exact cosine search, cache bounds, and candidate filtering."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings
from backend.core.database import create_db_engine
from backend.models import (
    Agent,
    AgentKnowledgeBase,
    Document,
    DocumentChunk,
    DocumentEmbedding,
    KnowledgeBase,
    User,
)
from backend.services.embedding_service import VECTOR_FORMAT_FLOAT32_LE, serialize_float32_le
from backend.services.knowledge_cache import (
    KnowledgeCache,
    reset_shared_knowledge_cache,
)
from backend.services.model_manager import ModelManager
from backend.services.retrieval_service import (
    select_relevant_chunks,
)
from backend.services.vector_search_service import (
    EmbeddingCompatibilityError,
    ExactSearchCapacityError,
    InvalidRetrievalQueryError,
    search_agent_knowledge_vectors,
    search_knowledge_base_vectors,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [idx for idx, _ in enumerate(text.split())]


class _TopicSentenceTransformer:
    """Deterministic topic-aligned 384-d encoder for retrieval unit tests."""

    def __init__(self, model_id: str = "BAAI/bge-small-en-v1.5", **kwargs) -> None:
        self.model_id = model_id
        self.kwargs = kwargs
        self.max_seq_length = 512
        self.tokenizer = _FakeTokenizer()
        self.encode_calls: list[list[str]] = []

    def _first_module(self):
        cfg = type("Cfg", (), {"_commit_hash": "rev_bge_eval_1"})()
        return type("Mod", (), {"auto_model": type("AM", (), {"config": cfg})()})()

    def get_embedding_dimension(self) -> int:
        return 384

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts: list[str], normalize_embeddings: bool = True, **_kwargs):
        self.encode_calls.append(list(texts))
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for idx, text in enumerate(texts):
            lowered = text.lower()
            vec = np.zeros(384, dtype=np.float32)
            # Assign orthogonal semantic subspaces for known test domains.
            if any(w in lowered for w in ("refund", "return", "days", "delivery")):
                vec[0] = 1.0
            if any(w in lowered for w in ("fee", "price", "inr", "cost", "premium", "billing")):
                vec[1] = 1.0
            if any(w in lowered for w in ("support", "hours", "monday", "friday", "nr-4821", "code")):
                vec[2] = 1.0
            if any(w in lowered for w in ("latency", "whisper", "kokoro", "voice")):
                vec[3] = 1.0
            if np.linalg.norm(vec) == 0.0:
                seed = int.from_bytes(hashlib.sha256(lowered.encode("utf-8")).digest()[:4], "little")
                rng = np.random.default_rng(seed)
                vec = rng.normal(0.0, 1.0, size=384).astype(np.float32)
                vec[:8] = 0.0
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            out[idx] = vec
        return out


def _setup_db(tmp_path: Path):
    db_file = tmp_path / "vector_search.db"
    database_url = f"sqlite:///{db_file}"
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(database_url)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    return engine, factory


def test_vector_search_cosine_correctness_filtering_and_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact cosine ranking, status exclusion, revision checks, and owner isolation."""
    import sentence_transformers

    fake_st = _TopicSentenceTransformer()
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda mid, **kw: fake_st)
    reset_shared_knowledge_cache()

    engine, factory = _setup_db(tmp_path)
    settings = Settings(DATABASE_URL=f"sqlite:///{tmp_path / 'vector_search.db'}")
    manager = ModelManager(settings)
    try:
        emb_provider = manager.get_embedding()
        emb_provider.initialize()

        with factory() as db:
            alice = User(email="alice@example.com", display_name="Alice", password_hash="x", is_active=True)
            bob = User(email="bob@example.com", display_name="Bob", password_hash="y", is_active=True)
            db.add_all([alice, bob])
            db.flush()

            kb_alice = KnowledgeBase(owner_id=alice.id, name="Alice KB", is_active=True)
            kb_inactive = KnowledgeBase(owner_id=alice.id, name="Old KB", is_active=False)
            kb_bob = KnowledgeBase(owner_id=bob.id, name="Bob Secret KB", is_active=True)
            db.add_all([kb_alice, kb_inactive, kb_bob])
            db.flush()

            agent_alice = Agent(owner_id=alice.id, name="Alice Agent", system_prompt="Be concise.")
            db.add(agent_alice)
            db.flush()
            db.add_all([
                AgentKnowledgeBase(agent_id=agent_alice.id, knowledge_base_id=kb_alice.id),
                AgentKnowledgeBase(agent_id=agent_alice.id, knowledge_base_id=kb_inactive.id),
            ])

            # Ready document for Alice (2 chunks: refund + pricing)
            doc_ready = Document(
                knowledge_base_id=kb_alice.id,
                original_filename="policy.md",
                storage_key="k1.md",
                file_type="markdown",
                file_size=100,
                sha256_hash="a" * 64,
                status="ready",
                chunk_count=2,
                embedded_chunk_count=2,
            )
            # Non-ready document inside same KB that must be excluded before ranking
            doc_processing = Document(
                knowledge_base_id=kb_alice.id,
                original_filename="draft.md",
                storage_key="k2.md",
                file_type="markdown",
                file_size=100,
                sha256_hash="b" * 64,
                status="processing",
                chunk_count=1,
                embedded_chunk_count=1,
            )
            # Ready document inside inactive KB (excluded)
            doc_inactive_kb = Document(
                knowledge_base_id=kb_inactive.id,
                original_filename="archived.md",
                storage_key="k3.md",
                file_type="markdown",
                file_size=100,
                sha256_hash="c" * 64,
                status="ready",
                chunk_count=1,
                embedded_chunk_count=1,
            )
            # Bob's private doc
            doc_bob = Document(
                knowledge_base_id=kb_bob.id,
                original_filename="bob_secret.md",
                storage_key="k4.md",
                file_type="markdown",
                file_size=100,
                sha256_hash="d" * 64,
                status="ready",
                chunk_count=1,
                embedded_chunk_count=1,
            )
            db.add_all([doc_ready, doc_processing, doc_inactive_kb, doc_bob])
            db.flush()

            texts = [
                ("Customers can request a refund within 17 days of delivery.", doc_ready.id, 0),
                ("The premium monthly plan fee is INR 749.", doc_ready.id, 1),
                ("Refund draft should never leak before ready.", doc_processing.id, 0),
                ("Refund in inactive KB should be excluded.", doc_inactive_kb.id, 0),
                ("Bob refund secret should never leak to Alice.", doc_bob.id, 0),
            ]
            for text, did, cidx in texts:
                chunk = DocumentChunk(
                    document_id=did,
                    chunk_index=cidx,
                    chunk_text=text,
                    token_count=len(text.split()),
                    character_count=len(text),
                    page_start=1,
                    page_end=1,
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
                db.add(chunk)
                db.flush()
                vec, _ = emb_provider.embed_text(text)
                db.add(
                    DocumentEmbedding(
                        chunk_id=chunk.id,
                        embedding_model=emb_provider.model_id,
                        model_revision=emb_provider.resolved_revision,
                        embedding_dimension=384,
                        vector_blob=serialize_float32_le(vec, expected_dim=384),
                        vector_format=VECTOR_FORMAT_FLOAT32_LE,
                        is_normalized=True,
                        preprocessing_config="{}",
                    )
                )
            db.commit()

            cache = KnowledgeCache(max_matrix_bytes=1024 * 1024, max_query_entries=32)

            # Query validation rejection
            with pytest.raises(InvalidRetrievalQueryError):
                search_knowledge_base_vectors(
                    db,
                    owner_id=alice.id,
                    knowledge_base_id=kb_alice.id,
                    query="   ",
                    candidate_k=5,
                    model_manager=manager,
                    settings=settings,
                    cache=cache,
                )

            # Search Alice's agent -> finds refund chunk #1 (~1.0 cosine similarity)
            res = search_agent_knowledge_vectors(
                db,
                owner_id=alice.id,
                agent_id=agent_alice.id,
                query="What is the refund period in days?",
                candidate_k=5,
                model_manager=manager,
                settings=settings,
                cache=cache,
            )
            assert res.candidate_chunk_count == 2
            assert res.cache_hit is False
            assert len(res.candidates) == 2
            assert res.candidates[0].document_id == doc_ready.id
            assert res.candidates[0].similarity_score == pytest.approx(1.0, abs=1e-4)
            assert res.candidates[1].similarity_score == pytest.approx(0.0, abs=1e-4)

            # Second identical search hits both query + KB caches cleanly with 0 embed work
            calls_before = len(fake_st.encode_calls)
            res2 = search_agent_knowledge_vectors(
                db,
                owner_id=alice.id,
                agent_id=agent_alice.id,
                query="What is the refund period in days?",
                candidate_k=5,
                model_manager=manager,
                settings=settings,
                cache=cache,
            )
            assert res2.cache_hit is True
            assert len(fake_st.encode_calls) == calls_before

            # Threshold filtering drops 0.0 pricing chunk -> only 1 chunk returned
            filtered = select_relevant_chunks(res2, top_k=3, min_similarity=0.45)
            assert len(filtered) == 1
            assert "17 days" in filtered[0].text

            # Irrelevant query returns zero chunks cleanly when filtered
            irrel = search_agent_knowledge_vectors(
                db,
                owner_id=alice.id,
                agent_id=agent_alice.id,
                query="Who discovered Antarctica penguins?",
                candidate_k=5,
                model_manager=manager,
                settings=settings,
                cache=cache,
            )
            assert select_relevant_chunks(irrel, top_k=3, min_similarity=0.45) == []

            # Capacity limit guard triggers cleanly when RETRIEVAL_MAX_EXACT_SEARCH_CHUNKS is small
            tight_settings = Settings(
                DATABASE_URL=settings.DATABASE_URL,
                RETRIEVAL_MAX_EXACT_SEARCH_CHUNKS=1,
            )
            with pytest.raises(ExactSearchCapacityError):
                search_knowledge_base_vectors(
                    db,
                    owner_id=alice.id,
                    knowledge_base_id=kb_alice.id,
                    query="refund policy",
                    candidate_k=3,
                    model_manager=manager,
                    settings=tight_settings,
                    cache=cache,
                )

            # Tiny cache triggers bounded batched non-cached scan seamlessly
            tiny_cache = KnowledgeCache(max_matrix_bytes=64, max_query_entries=0)
            batched = search_knowledge_base_vectors(
                db,
                owner_id=alice.id,
                knowledge_base_id=kb_alice.id,
                query="How much is the premium fee?",
                candidate_k=5,
                model_manager=manager,
                settings=settings,
                cache=tiny_cache,
            )
            assert batched.cache_hit is False
            assert "INR 749" in batched.candidates[0].text
            assert tiny_cache.stats()["kb_entries"] == 0

            # Simulate embedding revision bump -> model-version-aware cache miss & compatibility error
            emb_provider.resolved_revision = "rev_bge_eval_2"
            with pytest.raises(EmbeddingCompatibilityError):
                search_knowledge_base_vectors(
                    db,
                    owner_id=alice.id,
                    knowledge_base_id=kb_alice.id,
                    query="refund period",
                    candidate_k=5,
                    model_manager=manager,
                    settings=settings,
                    cache=cache,
                )
    finally:
        reset_shared_knowledge_cache()
        manager.shutdown()
        engine.dispose()


def test_knowledge_cache_lru_and_invalidation() -> None:
    """Verify cache memory limits, LRU eviction, and KB/owner invalidation."""
    from backend.services.knowledge_cache import CachedChunkRecord, CachedKBVectors

    cache = KnowledgeCache(max_matrix_bytes=4096, max_query_entries=2)
    q1 = np.ones(384, dtype=np.float32) / np.sqrt(384)
    cache.put_query_vector(("q1",), q1)
    cache.put_query_vector(("q2",), q1)
    cache.put_query_vector(("q3",), q1)
    assert cache.get_query_vector(("q1",)) is None  # LRU evicted
    assert cache.get_query_vector(("q3",)) is not None

    owner_a = uuid4()
    owner_b = uuid4()
    kb1, kb2, kb3 = uuid4(), uuid4(), uuid4()
    chunk = CachedChunkRecord(
        knowledge_base_id=kb1,
        document_id=uuid4(),
        document_name="doc.txt",
        chunk_id=uuid4(),
        chunk_index=0,
        page_start=1,
        page_end=1,
        section_heading=None,
        chunk_text="text",
        token_count=1,
        content_hash="h",
    )
    mat = np.ones((2, 384), dtype=np.float32)  # 3072 bytes
    entry1 = CachedKBVectors(("k1",), owner_a, kb1, mat, (chunk, chunk), 3072)
    entry2 = CachedKBVectors(("k2",), owner_b, kb2, mat, (chunk, chunk), 3072)
    entry_oversized = CachedKBVectors(("k3",), owner_a, kb3, mat, (chunk, chunk), 8192)

    assert cache.put_kb_vectors(entry1) is True
    assert cache.put_kb_vectors(entry_oversized) is False
    assert cache.put_kb_vectors(entry2) is True  # Evicts entry1 to stay <= 4096 bytes
    assert cache.get_kb_vectors(("k1",)) is None
    assert cache.get_kb_vectors(("k2",)) is not None

    assert cache.invalidate_knowledge_base(kb2) == 1
    assert cache.get_kb_vectors(("k2",)) is None
