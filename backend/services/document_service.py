"""Service layer for document uploads, deduplication, listing, and deletion."""

from __future__ import annotations

from collections.abc import Callable
import logging
from uuid import UUID, uuid4

from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.models.document import DOCUMENT_STATUSES, Document
from backend.models.document_chunk import DocumentChunk
from backend.models.knowledge_base import KnowledgeBase
from backend.services.knowledge_base_service import (
    KnowledgeBaseInactiveError,
    get_knowledge_base,
)
from backend.services.knowledge_cache import get_shared_knowledge_cache
from backend.services.storage_service import (
    cleanup_path,
    commit_staged_file,
    delete_stored_file,
    save_upload_incrementally,
)

logger = logging.getLogger("voice_ai_platform.document_service")


class DocumentNotFoundError(Exception):
    """Raised when a document does not exist or belongs to another user."""


class DuplicateDocumentError(ValueError):
    """Raised when an identical SHA-256 document already exists in the KB."""


class DocumentServiceError(Exception):
    """Raised when an unexpected database failure occurs in document management."""


def get_storage_usage(db: Session, *, owner_id: UUID, kb_id: UUID) -> tuple[int, int]:
    """Return `(user_used_bytes, kb_used_bytes)` across persisted documents."""
    user_total = int(
        db.execute(
            select(func.coalesce(func.sum(Document.file_size), 0))
            .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
            .where(KnowledgeBase.owner_id == owner_id)
        ).scalar_one()
    )
    kb_total = int(
        db.execute(
            select(func.coalesce(func.sum(Document.file_size), 0)).where(
                Document.knowledge_base_id == kb_id
            )
        ).scalar_one()
    )
    return user_total, kb_total


async def upload_document(
    db: Session,
    *,
    kb_id: UUID,
    owner_id: UUID,
    upload: UploadFile,
    settings: Settings,
    enqueue_fn: Callable[[UUID], bool] | None = None,
) -> Document:
    """Validate ownership/quotas, stream file safely, persist metadata, and enqueue processing."""
    kb = get_knowledge_base(db, kb_id, owner_id=owner_id)
    if not kb.is_active:
        await upload.close()
        raise KnowledgeBaseInactiveError(
            "Cannot upload documents into an inactive knowledge base."
        )

    user_used_bytes, kb_used_bytes = get_storage_usage(
        db,
        owner_id=owner_id,
        kb_id=kb.id,
    )
    doc_id = uuid4()

    staged = await save_upload_incrementally(
        upload,
        settings=settings,
        owner_id=owner_id,
        kb_id=kb.id,
        doc_id=doc_id,
        user_used_bytes=user_used_bytes,
        kb_used_bytes=kb_used_bytes,
    )

    try:
        dup = db.scalar(
            select(Document.id).where(
                Document.knowledge_base_id == kb.id,
                Document.sha256_hash == staged.sha256_hash,
            )
        )
        if dup is not None:
            cleanup_path(staged.temp_path)
            raise DuplicateDocumentError(
                "Duplicate document detected: an identical file already exists in this knowledge base."
            )

        commit_staged_file(staged.temp_path, staged.final_path)

        doc = Document(
            id=doc_id,
            knowledge_base_id=kb.id,
            original_filename=staged.original_filename,
            storage_key=staged.storage_key,
            file_type=staged.file_type,
            file_size=staged.file_size,
            sha256_hash=staged.sha256_hash,
            status="uploaded",
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
    except DuplicateDocumentError:
        cleanup_path(staged.temp_path)
        raise
    except IntegrityError as exc:
        db.rollback()
        cleanup_path(staged.temp_path)
        cleanup_path(staged.final_path)
        raise DuplicateDocumentError(
            "Duplicate document detected in this knowledge base."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        cleanup_path(staged.temp_path)
        cleanup_path(staged.final_path)
        logger.error("Database failure persisting document metadata for kb=%s.", kb.id)
        raise DocumentServiceError("Unable to store uploaded document metadata.") from exc
    except Exception:
        db.rollback()
        cleanup_path(staged.temp_path)
        cleanup_path(staged.final_path)
        raise

    if settings.KNOWLEDGE_AUTO_PROCESS_ON_UPLOAD and enqueue_fn is not None:
        enqueue_fn(doc.id)
        db.refresh(doc)

    logger.info(
        "Uploaded document id=%s kb=%s type=%s size=%d status=%s",
        doc.id,
        kb.id,
        doc.file_type,
        doc.file_size,
        doc.status,
    )
    return doc


def list_documents(
    db: Session,
    *,
    kb_id: UUID,
    owner_id: UUID,
    limit: int = 20,
    offset: int = 0,
    status_filter: str | None = None,
) -> tuple[list[Document], int]:
    """List documents inside an owner's knowledge base deterministically."""
    kb = get_knowledge_base(db, kb_id, owner_id=owner_id)
    if status_filter is not None and status_filter not in DOCUMENT_STATUSES:
        raise ValueError(
            f"Unsupported document status filter '{status_filter}'."
        )

    filters = [Document.knowledge_base_id == kb.id]
    if status_filter is not None:
        filters.append(Document.status == status_filter)

    try:
        total = int(
            db.execute(select(func.count(Document.id)).where(*filters)).scalar_one()
        )
        stmt = (
            select(Document)
            .where(*filters)
            .order_by(Document.created_at.desc(), Document.id.asc())
            .limit(limit)
            .offset(offset)
        )
        items = list(db.execute(stmt).scalars().all())
    except SQLAlchemyError as exc:
        raise DocumentServiceError("Unable to retrieve documents.") from exc

    return items, total


def get_document(
    db: Session,
    *,
    doc_id: UUID,
    owner_id: UUID,
) -> Document:
    """Retrieve a single document enforcing knowledge-base ownership."""
    try:
        doc = db.scalar(
            select(Document)
            .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
            .where(Document.id == doc_id, KnowledgeBase.owner_id == owner_id)
        )
    except SQLAlchemyError as exc:
        raise DocumentServiceError("Unable to retrieve document.") from exc

    if doc is None:
        raise DocumentNotFoundError(f"Document {doc_id} not found.")
    return doc


def delete_document(
    db: Session,
    *,
    doc_id: UUID,
    owner_id: UUID,
    settings: Settings,
    cancel_fn: Callable[[UUID], None] | None = None,
) -> None:
    """Cancel active processing if any, remove DB row, and delete stored file."""
    doc = get_document(db, doc_id=doc_id, owner_id=owner_id)
    storage_key = doc.storage_key
    kb_id = doc.knowledge_base_id

    if cancel_fn is not None:
        cancel_fn(doc.id)

    try:
        db.delete(doc)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database failure deleting document id=%s.", doc_id)
        raise DocumentServiceError("Unable to delete document.") from exc

    get_shared_knowledge_cache().invalidate_knowledge_base(kb_id)

    try:
        delete_stored_file(settings, storage_key)
    except Exception:
        logger.warning("Failed to remove stored file for deleted document id=%s.", doc_id)

    logger.info("Deleted document id=%s", doc_id)


def list_document_chunks(
    db: Session,
    *,
    doc_id: UUID,
    owner_id: UUID,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[DocumentChunk], int]:
    """List extracted chunks for an owner's document in deterministic chunk_index order."""
    doc = get_document(db, doc_id=doc_id, owner_id=owner_id)
    try:
        total = int(
            db.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.document_id == doc.id
                )
            ).scalar_one()
        )
        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id)
            .order_by(DocumentChunk.chunk_index.asc())
            .limit(limit)
            .offset(offset)
        )
        items = list(db.execute(stmt).scalars().all())
    except SQLAlchemyError as exc:
        raise DocumentServiceError("Unable to retrieve document chunks.") from exc
    return items, total
