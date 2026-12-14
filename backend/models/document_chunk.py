"""ORM model for persisted deterministic document chunks."""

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
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.document import Document
    from backend.models.document_embedding import DocumentEmbedding


class DocumentChunk(Base):
    """Token-bounded text chunk extracted from an uploaded document."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        CheckConstraint("token_count > 0", name="chunk_token_count_positive"),
        CheckConstraint("character_count > 0", name="chunk_char_count_positive"),
        CheckConstraint(
            "page_start IS NULL OR page_start >= 1",
            name="chunk_page_start_positive",
        ),
        CheckConstraint(
            "page_end IS NULL OR page_start IS NULL OR page_end >= page_start",
            name="chunk_page_range_valid",
        ),
        UniqueConstraint("document_id", "chunk_index", name="uq_doc_chunks_doc_index"),
        Index("ix_doc_chunks_doc_index", "document_id", "chunk_index"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    character_count: Mapped[int] = mapped_column(Integer, nullable=False)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_heading: Mapped[str | None] = mapped_column(String(255), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    document: Mapped[Document] = relationship(
        "Document",
        back_populates="chunks",
    )
    embeddings: Mapped[list[DocumentEmbedding]] = relationship(
        "DocumentEmbedding",
        back_populates="chunk",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        """Return safe representation without leaking private chunk text."""
        return (
            f"DocumentChunk(id={self.id!r}, doc_id={self.document_id!r}, "
            f"chunk_index={self.chunk_index!r}, tokens={self.token_count!r})"
        )
