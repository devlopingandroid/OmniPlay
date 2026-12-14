"""ORM model for uploaded documents and strict ingestion lifecycle state transitions."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.document_chunk import DocumentChunk
    from backend.models.knowledge_base import KnowledgeBase

DOCUMENT_STATUSES = (
    "uploaded",
    "queued",
    "processing",
    "embedding",
    "ready",
    "failed",
)

SUPPORTED_DOCUMENT_FILE_TYPES = ("pdf", "txt", "markdown")

VALID_DOCUMENT_TRANSITIONS: dict[str, frozenset[str]] = {
    "uploaded": frozenset({"queued", "failed"}),
    "queued": frozenset({"processing", "failed"}),
    "processing": frozenset({"embedding", "queued", "failed"}),
    "embedding": frozenset({"ready", "queued", "failed"}),
    "ready": frozenset({"queued"}),
    "failed": frozenset({"queued"}),
}


def validate_document_transition(
    current_status: str,
    target_status: str,
    *,
    chunk_count: int = 0,
    embedded_chunk_count: int = 0,
) -> None:
    """Enforce valid document lifecycle transitions and the ready completeness invariant."""
    if target_status not in DOCUMENT_STATUSES:
        raise ValueError(
            f"Unsupported document status '{target_status}'. Expected one of {DOCUMENT_STATUSES}."
        )
    if current_status == target_status:
        return
    allowed = VALID_DOCUMENT_TRANSITIONS.get(current_status, frozenset())
    if target_status not in allowed:
        raise ValueError(
            f"Invalid document status transition '{current_status}' -> '{target_status}'."
        )
    if target_status == "ready" and (
        chunk_count <= 0 or embedded_chunk_count != chunk_count
    ):
        raise ValueError(
            "Document cannot transition to 'ready' without non-zero persisted chunks and matching embeddings."
        )


class Document(Base):
    """Persisted metadata and processing state for an uploaded knowledge document."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("file_size > 0", name="doc_file_size_positive"),
        CheckConstraint("character_count >= 0", name="doc_char_count_non_negative"),
        CheckConstraint("chunk_count >= 0", name="doc_chunk_count_non_negative"),
        CheckConstraint(
            "embedded_chunk_count >= 0",
            name="doc_embedded_count_non_negative",
        ),
        CheckConstraint(
            "file_type IN ('pdf', 'txt', 'markdown')",
            name="doc_valid_file_type",
        ),
        CheckConstraint(
            "status IN ('uploaded', 'queued', 'processing', 'embedding', 'ready', 'failed')",
            name="doc_valid_status",
        ),
        UniqueConstraint(
            "knowledge_base_id",
            "sha256_hash",
            name="uq_documents_kb_sha256",
        ),
        Index("ix_documents_kb_id_created_at", "knowledge_base_id", "created_at"),
        Index("ix_documents_status_updated_at", "status", "updated_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_key: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
    )
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="uploaded",
        index=True,
    )
    processing_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    character_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedded_chunk_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    ingestion_version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )
    processed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    knowledge_base: Mapped[KnowledgeBase] = relationship(
        "KnowledgeBase",
        back_populates="documents",
    )
    chunks: Mapped[list[DocumentChunk]] = relationship(
        "DocumentChunk",
        back_populates="document",
        order_by="DocumentChunk.chunk_index.asc()",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @validates("status")
    def _validate_status(self, _key: str, value: str) -> str:
        if value not in DOCUMENT_STATUSES:
            raise ValueError(
                f"Invalid document status {value!r}. Expected one of {DOCUMENT_STATUSES}."
            )
        return value

    def __repr__(self) -> str:
        """Return safe representation excluding file system paths or content."""
        return (
            f"Document(id={self.id!r}, kb_id={self.knowledge_base_id!r}, "
            f"file_type={self.file_type!r}, status={self.status!r})"
        )
