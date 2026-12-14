"""End-to-end synchronous document ingestion worker: extract -> chunk -> embed -> atomic commit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import time
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings
from backend.models.base import utc_now
from backend.models.document import Document, validate_document_transition
from backend.models.document_chunk import DocumentChunk
from backend.models.document_embedding import DocumentEmbedding
from backend.models.knowledge_base import KnowledgeBase
from backend.services.embedding_service import VECTOR_FORMAT_FLOAT32_LE, serialize_float32_le
from backend.services.knowledge_cache import get_shared_knowledge_cache
from backend.services.storage_service import get_storage_root, resolve_safe_storage_path
from backend.services.text_chunker import (
    HuggingFaceTokenCounter,
    TextChunker,
)
from backend.services.text_extractor import extract_document_text

logger = logging.getLogger("voice_ai_platform.document_processor")


class DocumentCancelledError(RuntimeError):
    """Raised internally when a document is deleted or cancelled mid-ingestion."""


@dataclass(frozen=True)
class IngestionMetrics:
    """Measured per-stage timings for a single document ingestion run."""

    extraction_seconds: float
    chunking_seconds: float
    embedding_seconds: float
    persistence_seconds: float
    total_seconds: float
    page_count: int | None
    character_count: int
    chunk_count: int
    embedded_chunk_count: int


def _sanitize_error_message(exc: Exception) -> str:
    """Return a clean user-facing error message without leaking local paths or text."""
    msg = str(exc).strip()
    if not msg:
        return f"Document processing failed ({type(exc).__name__})."
    # Strip Windows/POSIX path tokens just in case an underlying exception formatted a path.
    if "\\" in msg or ":/" in msg or "C:" in msg:
        return f"Document processing failed ({type(exc).__name__})."
    return msg[:500]


def process_document_pipeline(
    *,
    doc_id: UUID,
    db_bind: Any,
    settings: Settings,
    embedding_provider: Any,
    is_cancelled: Callable[[UUID], bool],
    wait_for_voice_idle: Callable[[], None] | None = None,
) -> IngestionMetrics | None:
    """Execute complete extraction -> normalization -> chunking -> embedding -> atomic DB save."""
    session_factory = sessionmaker(
        bind=db_bind,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    total_t0 = time.perf_counter()

    # Step 1: Claim queued/uploaded document cleanly in short write transaction.
    db = session_factory()
    try:
        doc = db.get(Document, doc_id)
        if doc is None or is_cancelled(doc_id):
            db.rollback()
            return None
        kb = db.get(KnowledgeBase, doc.knowledge_base_id)
        if kb is None or not kb.is_active:
            validate_document_transition(doc.status, "failed")
            doc.status = "failed"
            doc.processing_error = "Knowledge base is inactive."
            doc.updated_at = utc_now()
            db.commit()
            return None

        validate_document_transition(doc.status, "processing")
        doc.status = "processing"
        doc.processing_error = None
        doc.ingestion_version += 1
        run_version = doc.ingestion_version
        storage_key = doc.storage_key
        file_type = doc.file_type
        doc.updated_at = utc_now()
        db.commit()
    finally:
        db.close()

    try:
        if is_cancelled(doc_id):
            raise DocumentCancelledError("Document deleted or cancelled before extraction.")

        # Step 2: Resolve safe storage path and extract/normalize text off DB lock.
        storage_root = get_storage_root(settings)
        file_path = resolve_safe_storage_path(storage_root, storage_key)
        if not file_path.is_file():
            raise FileNotFoundError("Stored document payload is missing from private storage.")

        t_ext0 = time.perf_counter()
        extracted = extract_document_text(
            file_path,
            file_type=file_type,
            max_pages=settings.KNOWLEDGE_MAX_PDF_PAGES,
            max_chars=settings.KNOWLEDGE_MAX_EXTRACTED_CHARS,
            min_meaningful_chars=settings.KNOWLEDGE_MIN_MEANINGFUL_CHARS,
        )
        extraction_seconds = round(time.perf_counter() - t_ext0, 4)

        if is_cancelled(doc_id):
            raise DocumentCancelledError("Document deleted or cancelled after extraction.")

        # Step 3: Ensure embedding engine is initialized off DB lock before chunking so actual tokenizer is used.
        if wait_for_voice_idle is not None:
            wait_for_voice_idle()
        embedding_provider.initialize()
        tokenizer = embedding_provider.get_tokenizer() if hasattr(embedding_provider, "get_tokenizer") else None
        token_counter = HuggingFaceTokenCounter(tokenizer) if tokenizer is not None else None

        # Step 4: Intelligent token-bounded chunking
        t_chunk0 = time.perf_counter()
        chunker = TextChunker(
            target_tokens=settings.KNOWLEDGE_CHUNK_TARGET_TOKENS,
            overlap_tokens=settings.KNOWLEDGE_CHUNK_OVERLAP_TOKENS,
            max_tokens=settings.KNOWLEDGE_CHUNK_MAX_TOKENS,
            max_chunks=settings.KNOWLEDGE_MAX_CHUNKS_PER_DOC,
            token_counter=token_counter,
        )
        candidates = chunker.chunk_document(extracted)
        if not candidates:
            raise ValueError("Document extraction yielded zero valid text chunks.")
        chunking_seconds = round(time.perf_counter() - t_chunk0, 4)

        if is_cancelled(doc_id):
            raise DocumentCancelledError("Document deleted or cancelled after chunking.")

        # Transition document -> embedding with extraction counts recorded before batch inference.
        db = session_factory()
        try:
            doc = db.get(Document, doc_id)
            if doc is None or doc.ingestion_version != run_version or is_cancelled(doc_id):
                db.rollback()
                raise DocumentCancelledError("Document missing or superseded prior to embedding.")
            validate_document_transition(doc.status, "embedding")
            doc.status = "embedding"
            doc.page_count = extracted.page_count
            doc.character_count = extracted.character_count
            doc.updated_at = utc_now()
            db.commit()
        finally:
            db.close()

        # Step 5: Generate and validate Float32 embeddings in conservative CPU batches.
        batch_size = max(1, int(settings.EMBEDDING_BATCH_SIZE))
        t_emb0 = time.perf_counter()
        packed_blobs: list[bytes] = []
        for idx in range(0, len(candidates), batch_size):
            if is_cancelled(doc_id):
                raise DocumentCancelledError("Document deleted or cancelled during embedding.")
            if wait_for_voice_idle is not None:
                wait_for_voice_idle()

            batch_texts = [c.chunk_text for c in candidates[idx : idx + batch_size]]
            vectors, _batch_metrics = embedding_provider.embed_batch(
                batch_texts,
                batch_size=batch_size,
            )
            for vec in vectors:
                packed_blobs.append(
                    serialize_float32_le(
                        vec,
                        expected_dim=int(embedding_provider.dimension),
                        require_normalized=bool(getattr(embedding_provider, "normalize", True)),
                    )
                )
        embedding_seconds = round(time.perf_counter() - t_emb0, 4)

        if len(packed_blobs) != len(candidates):
            raise RuntimeError("Generated embedding count does not match chunk count.")
        if is_cancelled(doc_id):
            raise DocumentCancelledError("Document deleted or cancelled before persistence.")

        # Step 6: Atomic DB replacement of chunks + embeddings + transition -> ready.
        t_db0 = time.perf_counter()
        prep_cfg_json = embedding_provider.get_preprocessing_config_json()
        db = session_factory()
        try:
            doc = db.get(Document, doc_id)
            if doc is None or doc.ingestion_version != run_version or is_cancelled(doc_id):
                db.rollback()
                raise DocumentCancelledError("Document deleted or superseded prior to commit.")

            # Replace any prior chunks atomically (cascade deletes old embeddings).
            old_chunk_ids = list(
                db.execute(
                    select(DocumentChunk.id).where(DocumentChunk.document_id == doc.id)
                ).scalars().all()
            )
            if old_chunk_ids:
                db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
                db.flush()

            new_chunk_rows: list[DocumentChunk] = []
            for cand in candidates:
                row = DocumentChunk(
                    document_id=doc.id,
                    chunk_index=cand.chunk_index,
                    chunk_text=cand.chunk_text,
                    token_count=cand.token_count,
                    character_count=cand.character_count,
                    page_start=cand.page_start,
                    page_end=cand.page_end,
                    section_heading=cand.section_heading,
                    content_hash=cand.content_hash,
                )
                db.add(row)
                new_chunk_rows.append(row)

            db.flush()

            for row, blob in zip(new_chunk_rows, packed_blobs, strict=True):
                db.add(
                    DocumentEmbedding(
                        chunk_id=row.id,
                        embedding_model=embedding_provider.model_id,
                        model_revision=embedding_provider.resolved_revision,
                        embedding_dimension=int(embedding_provider.dimension),
                        vector_blob=blob,
                        vector_format=VECTOR_FORMAT_FLOAT32_LE,
                        is_normalized=bool(getattr(embedding_provider, "normalize", True)),
                        preprocessing_config=prep_cfg_json,
                    )
                )

            db.flush()

            chunk_cnt = len(new_chunk_rows)
            emb_cnt = len(packed_blobs)
            validate_document_transition(
                doc.status,
                "ready",
                chunk_count=chunk_cnt,
                embedded_chunk_count=emb_cnt,
            )
            doc.chunk_count = chunk_cnt
            doc.embedded_chunk_count = emb_cnt
            doc.page_count = extracted.page_count
            doc.character_count = extracted.character_count
            doc.processing_error = None
            doc.status = "ready"
            doc.processed_at = utc_now()
            doc.updated_at = utc_now()
            kb_id_to_invalidate = doc.knowledge_base_id
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

        get_shared_knowledge_cache(settings).invalidate_knowledge_base(kb_id_to_invalidate)

        persistence_seconds = round(time.perf_counter() - t_db0, 4)
        total_seconds = round(time.perf_counter() - total_t0, 4)
        logger.info(
            "Ingested doc_id=%s pages=%s chars=%d chunks=%d extract=%.3fs chunk=%.3fs embed=%.3fs db=%.3fs total=%.3fs",
            doc_id,
            extracted.page_count,
            extracted.character_count,
            len(candidates),
            extraction_seconds,
            chunking_seconds,
            embedding_seconds,
            persistence_seconds,
            total_seconds,
        )
        return IngestionMetrics(
            extraction_seconds=extraction_seconds,
            chunking_seconds=chunking_seconds,
            embedding_seconds=embedding_seconds,
            persistence_seconds=persistence_seconds,
            total_seconds=total_seconds,
            page_count=extracted.page_count,
            character_count=extracted.character_count,
            chunk_count=len(candidates),
            embedded_chunk_count=len(packed_blobs),
        )

    except DocumentCancelledError:
        logger.info("Aborted ingestion cleanly for deleted/cancelled doc_id=%s", doc_id)
        return None
    except Exception as exc:
        sanitized = _sanitize_error_message(exc)
        logger.warning("Ingestion failed for doc_id=%s: %s", doc_id, type(exc).__name__)
        db = session_factory()
        try:
            doc = db.get(Document, doc_id)
            if doc is not None and not is_cancelled(doc_id):
                if doc.status != "failed":
                    doc.status = "failed"
                doc.processing_error = sanitized
                doc.updated_at = utc_now()
                kb_id_to_invalidate = doc.knowledge_base_id
                db.commit()
                get_shared_knowledge_cache(settings).invalidate_knowledge_base(kb_id_to_invalidate)
        except Exception:
            db.rollback()
        finally:
            db.close()
        return None
