"""Authorized exact cosine similarity vector search backed by SQLite Float32 BLOBs and NumPy."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.models.agent import Agent
from backend.models.agent_knowledge_base import AgentKnowledgeBase
from backend.models.document import Document
from backend.models.document_chunk import DocumentChunk
from backend.models.document_embedding import DocumentEmbedding
from backend.models.knowledge_base import KnowledgeBase
from backend.services.agent_service import AgentNotFoundError
from backend.services.embedding_service import (
    deserialize_float32_le,
    validate_embedding_compatibility,
)
from backend.services.llm_service import InactiveAgentError
from backend.services.knowledge_base_service import (
    KnowledgeBaseInactiveError,
    KnowledgeBaseNotFoundError,
)
from backend.services.knowledge_cache import (
    CachedChunkRecord,
    CachedKBVectors,
    KnowledgeCache,
    get_shared_knowledge_cache,
)
from backend.services.model_manager import ModelInitializationError, ModelManager

logger = logging.getLogger("voice_ai_platform.vector_search")


class InvalidRetrievalQueryError(ValueError):
    """Raised when a search query is empty or exceeds permitted length."""


class EmbeddingCompatibilityError(ValueError):
    """Raised when stored document vectors do not match active embedding engine configuration."""


class ExactSearchCapacityError(ValueError):
    """Raised when authorized candidate vectors exceed configured exact-search capacity."""


class VectorSearchError(RuntimeError):
    """Raised on sanitized database or numerical failures during vector search."""


@dataclass(frozen=True)
class VectorCandidate:
    """Raw similarity candidate returned by exact cosine search before final selection."""

    knowledge_base_id: UUID
    document_id: UUID
    document_name: str
    chunk_id: UUID
    chunk_index: int
    page_start: int | None
    page_end: int | None
    section_heading: str | None
    text: str
    token_count: int
    content_hash: str
    similarity_score: float


@dataclass(frozen=True)
class VectorSearchResult:
    """Authorized exact vector search output and stage latency breakdown."""

    candidates: list[VectorCandidate]
    candidate_chunk_count: int
    filtering_latency_seconds: float
    embedding_latency_seconds: float
    search_latency_seconds: float
    cache_hit: bool


def validate_query_text(query: str, *, max_chars: int) -> str:
    """Normalize whitespace and verify retrieval query length constraints."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        raise InvalidRetrievalQueryError("Search query must not be empty.")
    if len(cleaned) > max_chars:
        raise InvalidRetrievalQueryError(
            f"Search query exceeds maximum permitted length ({max_chars} characters)."
        )
    return cleaned


def _normalize_query_vector(raw_vec: np.ndarray, *, expected_dim: int) -> np.ndarray:
    """Validate finite query vector shape and ensure unit L2 norm for cosine dot product."""
    arr = np.asarray(raw_vec, dtype="<f4").reshape(-1)
    if arr.size != expected_dim:
        raise EmbeddingCompatibilityError(
            f"Query embedding dimension {arr.size} does not match expected {expected_dim}."
        )
    if not np.all(np.isfinite(arr)):
        raise VectorSearchError("Query embedding contains NaN or infinite values.")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise VectorSearchError("Query embedding has zero or invalid L2 norm.")
    return (arr / norm).astype("<f4", copy=False)


def _normalize_matrix_rows(matrix: np.ndarray) -> np.ndarray:
    """Ensure every row in a 2D Float32 vector matrix has unit L2 norm cleanly."""
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 1e-8):
        raise EmbeddingCompatibilityError(
            "Stored knowledge vectors contain corrupt zero-norm or non-finite values."
        )
    if np.all(np.abs(norms - 1.0) <= 1e-3):
        return matrix
    return (matrix / norms).astype("<f4", copy=False)


def _build_kb_snapshot_key(
    *,
    db: Session,
    owner_id: UUID,
    kb_id: UUID,
    ready_docs: list[Document],
    model_id: str,
    model_revision: str,
    dimension: int,
) -> tuple[object, ...]:
    bind = db.get_bind()
    bind_url = str(getattr(bind, "url", id(bind)))
    doc_sig = tuple(
        sorted(
            (
                str(doc.id),
                int(doc.ingestion_version),
                int(doc.chunk_count),
                doc.processed_at.isoformat() if doc.processed_at else "",
            )
            for doc in ready_docs
        )
    )
    return (
        bind_url,
        str(owner_id),
        str(kb_id),
        model_id,
        model_revision,
        int(dimension),
        doc_sig,
    )


def _embed_query_with_cache(
    *,
    query: str,
    embedding_provider: Any,
    cache: KnowledgeCache,
) -> tuple[np.ndarray, float, bool]:
    """Generate or reuse normalized Float32 query vector cleanly."""
    model_id = str(getattr(embedding_provider, "model_id", ""))
    revision = str(getattr(embedding_provider, "resolved_revision", "main"))
    expected_dim = int(getattr(embedding_provider, "dimension", 384))
    instruction = str(getattr(embedding_provider, "query_instruction", ""))
    normalize = bool(getattr(embedding_provider, "normalize", True))

    q_key = (model_id, revision, expected_dim, instruction, normalize, query)
    cached = cache.get_query_vector(q_key)
    if cached is not None:
        return cached, 0.0, True

    t0 = time.perf_counter()
    emb_output = embedding_provider.embed_query(query)
    wall_elapsed = round(time.perf_counter() - t0, 4)
    if isinstance(emb_output, tuple):
        raw_vec, provider_elapsed = emb_output
        elapsed = (
            round(float(provider_elapsed), 4)
            if provider_elapsed is not None
            else wall_elapsed
        )
    else:
        raw_vec = emb_output
        elapsed = wall_elapsed
    vec = _normalize_query_vector(raw_vec, expected_dim=expected_dim)
    cache.put_query_vector(q_key, vec)
    return vec, elapsed, False


def _validate_and_unpack_rows(
    rows: list[Any],
    *,
    kb_id: UUID,
    active_model: str,
    active_revision: str,
    active_dim: int,
) -> tuple[np.ndarray, tuple[CachedChunkRecord, ...]]:
    """Deserialize a batch of joined chunk + embedding rows into a normalized matrix."""
    vectors: list[np.ndarray] = []
    chunks: list[CachedChunkRecord] = []

    for emb, chunk, doc in rows:
        if not validate_embedding_compatibility(
            stored_model=emb.embedding_model,
            stored_revision=emb.model_revision,
            stored_dim=emb.embedding_dimension,
            active_model=active_model,
            active_revision=active_revision,
            active_dim=active_dim,
        ):
            raise EmbeddingCompatibilityError(
                "Stored document embeddings use an incompatible model version or dimension "
                f"({emb.embedding_model}@{emb.model_revision}, dim={emb.embedding_dimension}) "
                f"vs active ({active_model}@{active_revision}, dim={active_dim}). "
                "Reprocess the affected documents."
            )

        vec = deserialize_float32_le(emb.vector_blob, expected_dim=active_dim)
        vectors.append(vec)
        chunks.append(
            CachedChunkRecord(
                knowledge_base_id=kb_id,
                document_id=doc.id,
                document_name=doc.original_filename,
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section_heading=chunk.section_heading,
                chunk_text=chunk.chunk_text,
                token_count=chunk.token_count,
                content_hash=chunk.content_hash,
            )
        )

    if not vectors:
        return np.empty((0, active_dim), dtype="<f4"), ()

    mat = np.vstack(vectors).astype("<f4", copy=False)
    mat = _normalize_matrix_rows(mat)
    return mat, tuple(chunks)


def _fetch_kb_vectors(
    db: Session,
    *,
    owner_id: UUID,
    kb_id: UUID,
    ready_docs: list[Document],
    active_model: str,
    active_revision: str,
    active_dim: int,
    batch_size: int,
    cache: KnowledgeCache,
) -> tuple[np.ndarray | None, tuple[CachedChunkRecord, ...] | None, bool, bool]:
    """Load KB vectors from cache or SQLite.

    Returns (matrix, chunks, cache_hit, fits_cache). If a single KB is larger than cache budget,
    caller streams batch-by-batch without keeping the entire KB matrix cached.
    """
    cache_key = _build_kb_snapshot_key(
        db=db,
        owner_id=owner_id,
        kb_id=kb_id,
        ready_docs=ready_docs,
        model_id=active_model,
        model_revision=active_revision,
        dimension=active_dim,
    )
    cached = cache.get_kb_vectors(cache_key)
    if cached is not None:
        return cached.matrix, cached.chunks, True, True

    total_expected_chunks = sum(int(doc.chunk_count) for doc in ready_docs)
    approx_bytes = total_expected_chunks * active_dim * 4 + total_expected_chunks * 512
    fits_cache = approx_bytes <= cache._max_matrix_bytes

    if not fits_cache:
        return None, None, False, False

    ready_doc_ids = [doc.id for doc in ready_docs]
    all_rows: list[Any] = []
    offset = 0
    while True:
        stmt = (
            select(DocumentEmbedding, DocumentChunk, Document)
            .join(DocumentChunk, DocumentEmbedding.chunk_id == DocumentChunk.id)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.knowledge_base_id == kb_id,
                Document.id.in_(ready_doc_ids),
                Document.status == "ready",
                DocumentEmbedding.embedding_model == active_model,
                DocumentEmbedding.model_revision == active_revision,
            )
            .order_by(Document.id.asc(), DocumentChunk.chunk_index.asc())
            .limit(batch_size)
            .offset(offset)
        )
        batch_rows = list(db.execute(stmt).all())
        if not batch_rows:
            break
        all_rows.extend(batch_rows)
        if len(batch_rows) < batch_size:
            break
        offset += batch_size

    # Also ensure there are no incompatible embeddings left on these ready documents.
    incompat_row = db.scalar(
        select(DocumentEmbedding.id)
        .join(DocumentChunk, DocumentEmbedding.chunk_id == DocumentChunk.id)
        .where(
            DocumentChunk.document_id.in_(ready_doc_ids),
            (DocumentEmbedding.embedding_model != active_model)
            | (DocumentEmbedding.model_revision != active_revision)
            | (DocumentEmbedding.embedding_dimension != active_dim),
        )
        .limit(1)
    )
    if incompat_row is not None:
        raise EmbeddingCompatibilityError(
            "One or more documents contain embeddings from a different model or revision. "
            "Reprocess the affected documents."
        )

    matrix, chunk_records = _validate_and_unpack_rows(
        all_rows,
        kb_id=kb_id,
        active_model=active_model,
        active_revision=active_revision,
        active_dim=active_dim,
    )
    if len(chunk_records) != total_expected_chunks:
        raise EmbeddingCompatibilityError(
            "Document chunk/embedding counts are incomplete for the active embedding configuration. "
            "Reprocess the affected documents."
        )

    matrix.setflags(write=False)
    meta_bytes = sum(len(c.chunk_text) + 192 for c in chunk_records)
    entry = CachedKBVectors(
        cache_key=cache_key,
        owner_id=owner_id,
        kb_id=kb_id,
        matrix=matrix,
        chunks=chunk_records,
        byte_size=int(matrix.nbytes) + meta_bytes,
    )
    cache.put_kb_vectors(entry)
    return matrix, chunk_records, False, True


def _score_matrix_top_candidates(
    matrix: np.ndarray,
    chunks: tuple[CachedChunkRecord, ...],
    query_vec: np.ndarray,
    *,
    limit: int,
) -> list[VectorCandidate]:
    """Compute exact normalized dot-product scores with deterministic ordering."""
    if matrix.shape[0] == 0 or not chunks:
        return []
    scores = matrix @ query_vec
    if not np.all(np.isfinite(scores)):
        raise VectorSearchError("Cosine similarity computation produced non-finite values.")

    top_n = min(max(1, limit), int(scores.shape[0]))
    # Argpartition narrows cleanly in O(N), then sort deterministically with tie-breakers.
    if scores.shape[0] > top_n:
        idx_pool = np.argpartition(scores, -top_n)[-top_n:]
    else:
        idx_pool = np.arange(scores.shape[0])

    # Include any score ties right at the cutoff deterministically cleanly via bounded tolerance.
    min_pool_score = float(np.min(scores[idx_pool]))
    tied_mask = scores >= (min_pool_score - 1e-6)
    candidate_indices = np.flatnonzero(tied_mask)

    scored_items: list[tuple[float, str, str, int, CachedChunkRecord]] = []
    for idx in candidate_indices:
        chunk = chunks[int(idx)]
        score = float(np.clip(float(scores[int(idx)]), -1.0, 1.0))
        scored_items.append(
            (
                -score,
                str(chunk.knowledge_base_id),
                str(chunk.document_id),
                chunk.chunk_index,
                chunk,
            )
        )
    scored_items.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    return [
        VectorCandidate(
            knowledge_base_id=chunk.knowledge_base_id,
            document_id=chunk.document_id,
            document_name=chunk.document_name,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section_heading=chunk.section_heading,
            text=chunk.chunk_text,
            token_count=chunk.token_count,
            content_hash=chunk.content_hash,
            similarity_score=round(-neg_score, 6),
        )
        for neg_score, _, _, _, chunk in scored_items[:limit]
    ]


def _stream_batched_kb_candidates(
    db: Session,
    *,
    kb_id: UUID,
    ready_docs: list[Document],
    query_vec: np.ndarray,
    active_model: str,
    active_revision: str,
    active_dim: int,
    batch_size: int,
    limit: int,
) -> list[VectorCandidate]:
    """Bounded batch scan fallback when a single KB exceeds vector cache byte budget."""
    ready_doc_ids = [doc.id for doc in ready_docs]
    incompat = db.scalar(
        select(DocumentEmbedding.id)
        .join(DocumentChunk, DocumentEmbedding.chunk_id == DocumentChunk.id)
        .where(
            DocumentChunk.document_id.in_(ready_doc_ids),
            (DocumentEmbedding.embedding_model != active_model)
            | (DocumentEmbedding.model_revision != active_revision)
            | (DocumentEmbedding.embedding_dimension != active_dim),
        )
        .limit(1)
    )
    if incompat is not None:
        raise EmbeddingCompatibilityError(
            "One or more documents contain incompatible embeddings; reprocess required."
        )

    best: list[VectorCandidate] = []
    offset = 0
    while True:
        stmt = (
            select(DocumentEmbedding, DocumentChunk, Document)
            .join(DocumentChunk, DocumentEmbedding.chunk_id == DocumentChunk.id)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.knowledge_base_id == kb_id,
                Document.id.in_(ready_doc_ids),
                Document.status == "ready",
                DocumentEmbedding.embedding_model == active_model,
                DocumentEmbedding.model_revision == active_revision,
            )
            .order_by(Document.id.asc(), DocumentChunk.chunk_index.asc())
            .limit(batch_size)
            .offset(offset)
        )
        rows = list(db.execute(stmt).all())
        if not rows:
            break
        mat, chunks = _validate_and_unpack_rows(
            rows,
            kb_id=kb_id,
            active_model=active_model,
            active_revision=active_revision,
            active_dim=active_dim,
        )
        best.extend(
            _score_matrix_top_candidates(mat, chunks, query_vec, limit=limit)
        )
        best.sort(
            key=lambda c: (
                -c.similarity_score,
                str(c.knowledge_base_id),
                str(c.document_id),
                c.chunk_index,
            )
        )
        best = best[:limit]
        if len(rows) < batch_size:
            break
        offset += batch_size

    return best


def _execute_exact_search(
    db: Session,
    *,
    owner_id: UUID,
    kb_docs_map: dict[UUID, list[Document]],
    query: str,
    candidate_k: int,
    model_manager: ModelManager,
    settings: Settings,
    cache: KnowledgeCache,
    filtering_seconds: float,
) -> VectorSearchResult:
    """Embed normalized query once and perform exact authorized similarity ranking."""
    total_candidate_chunks = sum(
        int(doc.chunk_count)
        for docs in kb_docs_map.values()
        for doc in docs
    )
    if total_candidate_chunks <= 0:
        return VectorSearchResult(
            candidates=[],
            candidate_chunk_count=0,
            filtering_latency_seconds=filtering_seconds,
            embedding_latency_seconds=0.0,
            search_latency_seconds=0.0,
            cache_hit=False,
        )

    if total_candidate_chunks > settings.RETRIEVAL_MAX_EXACT_SEARCH_CHUNKS:
        raise ExactSearchCapacityError(
            f"Authorized candidate corpus ({total_candidate_chunks} chunks) exceeds "
            f"exact-search limit ({settings.RETRIEVAL_MAX_EXACT_SEARCH_CHUNKS})."
        )

    embedding_provider = model_manager.get_embedding()
    try:
        embedding_provider.initialize()
    except Exception as exc:
        raise ModelInitializationError(
            "Local embedding model is unavailable for retrieval."
        ) from exc

    active_model = str(embedding_provider.model_id)
    active_revision = str(embedding_provider.resolved_revision)
    active_dim = int(embedding_provider.dimension)

    query_vec, embed_seconds, query_hit = _embed_query_with_cache(
        query=query,
        embedding_provider=embedding_provider,
        cache=cache,
    )

    t_search0 = time.perf_counter()
    merged_candidates: list[VectorCandidate] = []
    kb_cache_hits = 0
    batch_size = max(100, int(settings.RETRIEVAL_BATCH_SCAN_SIZE))

    try:
        for kb_id, ready_docs in kb_docs_map.items():
            mat, chunks, kb_hit, cached_mode = _fetch_kb_vectors(
                db,
                owner_id=owner_id,
                kb_id=kb_id,
                ready_docs=ready_docs,
                active_model=active_model,
                active_revision=active_revision,
                active_dim=active_dim,
                batch_size=batch_size,
                cache=cache,
            )
            if kb_hit:
                kb_cache_hits += 1
            if cached_mode and mat is not None and chunks is not None:
                merged_candidates.extend(
                    _score_matrix_top_candidates(
                        mat,
                        chunks,
                        query_vec,
                        limit=candidate_k,
                    )
                )
            else:
                merged_candidates.extend(
                    _stream_batched_kb_candidates(
                        db,
                        kb_id=kb_id,
                        ready_docs=ready_docs,
                        query_vec=query_vec,
                        active_model=active_model,
                        active_revision=active_revision,
                        active_dim=active_dim,
                        batch_size=batch_size,
                        limit=candidate_k,
                    )
                )
    except (EmbeddingCompatibilityError, VectorSearchError):
        raise
    except SQLAlchemyError as exc:
        logger.error("Database failure reading candidate vectors.")
        raise VectorSearchError("Database error during semantic vector search.") from exc

    merged_candidates.sort(
        key=lambda c: (
            -c.similarity_score,
            str(c.knowledge_base_id),
            str(c.document_id),
            c.chunk_index,
        )
    )
    search_seconds = round(time.perf_counter() - t_search0, 4)

    return VectorSearchResult(
        candidates=merged_candidates[:candidate_k],
        candidate_chunk_count=total_candidate_chunks,
        filtering_latency_seconds=filtering_seconds,
        embedding_latency_seconds=embed_seconds,
        search_latency_seconds=search_seconds,
        cache_hit=bool(query_hit and kb_cache_hits == len(kb_docs_map)),
    )


def search_knowledge_base_vectors(
    db: Session,
    *,
    owner_id: UUID,
    knowledge_base_id: UUID,
    query: str,
    candidate_k: int,
    model_manager: ModelManager,
    settings: Settings,
    cache: KnowledgeCache | None = None,
) -> VectorSearchResult:
    """Authorize a single knowledge base and search its ready document vectors."""
    cleaned_query = validate_query_text(query, max_chars=settings.RETRIEVAL_MAX_QUERY_CHARS)
    active_cache = cache or get_shared_knowledge_cache(settings)

    t_filter0 = time.perf_counter()
    try:
        kb = db.scalar(
            select(KnowledgeBase).where(
                KnowledgeBase.id == knowledge_base_id,
                KnowledgeBase.owner_id == owner_id,
            )
        )
        if kb is None:
            raise KnowledgeBaseNotFoundError(
                f"Knowledge base {knowledge_base_id} not found."
            )
        if not kb.is_active:
            raise KnowledgeBaseInactiveError(
                "Knowledge base is inactive and cannot be searched."
            )

        ready_docs = list(
            db.execute(
                select(Document)
                .where(
                    Document.knowledge_base_id == kb.id,
                    Document.status == "ready",
                    Document.chunk_count > 0,
                    Document.embedded_chunk_count == Document.chunk_count,
                )
                .order_by(Document.id.asc())
            )
            .scalars()
            .all()
        )
    except (KnowledgeBaseNotFoundError, KnowledgeBaseInactiveError):
        raise
    except SQLAlchemyError as exc:
        logger.error("Database failure filtering authorized knowledge base %s.", knowledge_base_id)
        raise VectorSearchError("Unable to query knowledge base authorization scope.") from exc

    filtering_seconds = round(time.perf_counter() - t_filter0, 4)
    kb_docs_map = {kb.id: ready_docs} if ready_docs else {}

    return _execute_exact_search(
        db,
        owner_id=owner_id,
        kb_docs_map=kb_docs_map,
        query=cleaned_query,
        candidate_k=candidate_k,
        model_manager=model_manager,
        settings=settings,
        cache=active_cache,
        filtering_seconds=filtering_seconds,
    )


def search_agent_knowledge_vectors(
    db: Session,
    *,
    owner_id: UUID,
    agent_id: UUID,
    query: str,
    candidate_k: int,
    model_manager: ModelManager,
    settings: Settings,
    cache: KnowledgeCache | None = None,
    require_active_agent: bool = True,
) -> VectorSearchResult:
    """Authorize an owned agent and search across all attached active knowledge bases."""
    cleaned_query = validate_query_text(query, max_chars=settings.RETRIEVAL_MAX_QUERY_CHARS)
    active_cache = cache or get_shared_knowledge_cache(settings)

    t_filter0 = time.perf_counter()
    try:
        agent = db.scalar(
            select(Agent).where(
                Agent.id == agent_id,
                Agent.owner_id == owner_id,
            )
        )
        if agent is None:
            raise AgentNotFoundError(f"Agent {agent_id} not found.")
        if require_active_agent and not agent.is_active:
            raise InactiveAgentError("Requested agent is inactive.")

        active_kb_ids = list(
            db.execute(
                select(KnowledgeBase.id)
                .join(
                    AgentKnowledgeBase,
                    AgentKnowledgeBase.knowledge_base_id == KnowledgeBase.id,
                )
                .where(
                    AgentKnowledgeBase.agent_id == agent.id,
                    KnowledgeBase.owner_id == owner_id,
                    KnowledgeBase.is_active.is_(True),
                )
                .order_by(KnowledgeBase.id.asc())
            )
            .scalars()
            .all()
        )
        kb_docs_map: dict[UUID, list[Document]] = {}
        if active_kb_ids:
            ready_docs = list(
                db.execute(
                    select(Document)
                    .where(
                        Document.knowledge_base_id.in_(active_kb_ids),
                        Document.status == "ready",
                        Document.chunk_count > 0,
                        Document.embedded_chunk_count == Document.chunk_count,
                    )
                    .order_by(Document.knowledge_base_id.asc(), Document.id.asc())
                )
                .scalars()
                .all()
            )
            for doc in ready_docs:
                kb_docs_map.setdefault(doc.knowledge_base_id, []).append(doc)
    except (AgentNotFoundError, InactiveAgentError):
        raise
    except SQLAlchemyError as exc:
        logger.error("Database failure filtering authorized KBs for agent=%s.", agent_id)
        raise VectorSearchError("Unable to resolve authorized knowledge scope.") from exc

    filtering_seconds = round(time.perf_counter() - t_filter0, 4)

    return _execute_exact_search(
        db,
        owner_id=owner_id,
        kb_docs_map=kb_docs_map,
        query=cleaned_query,
        candidate_k=candidate_k,
        model_manager=model_manager,
        settings=settings,
        cache=active_cache,
        filtering_seconds=filtering_seconds,
    )


def count_ready_agent_chunks(
    db: Session,
    *,
    owner_id: UUID,
    agent_id: UUID,
) -> int:
    """Fast authorization-scoped check for whether an agent has searchable ready chunks."""
    total = db.execute(
        select(func.coalesce(func.sum(Document.chunk_count), 0))
        .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
        .join(
            AgentKnowledgeBase,
            AgentKnowledgeBase.knowledge_base_id == KnowledgeBase.id,
        )
        .where(
            AgentKnowledgeBase.agent_id == agent_id,
            KnowledgeBase.owner_id == owner_id,
            KnowledgeBase.is_active.is_(True),
            Document.status == "ready",
            Document.chunk_count > 0,
            Document.embedded_chunk_count == Document.chunk_count,
        )
    ).scalar_one()
    return int(total or 0)
