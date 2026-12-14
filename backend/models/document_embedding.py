"""ORM model for binary Float32 vector embeddings stored per document chunk."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.document_chunk import DocumentChunk


class DocumentEmbedding(Base):
    """Little-endian IEEE-754 Float32 binary vector associated with a document chunk."""

    __tablename__ = "document_embeddings"
    __table_args__ = (
        CheckConstraint("embedding_dimension > 0", name="emb_dim_positive"),
        CheckConstraint(
            "length(vector_blob) = embedding_dimension * 4",
            name="emb_blob_byte_length_matches_dim",
        ),
        UniqueConstraint(
            "chunk_id",
            "embedding_model",
            "model_revision",
            name="uq_doc_embeddings_chunk_model_rev",
        ),
        Index(
            "ix_doc_embeddings_model_rev",
            "embedding_model",
            "model_revision",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("document_chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    embedding_model: Mapped[str] = mapped_column(String(150), nullable=False)
    model_revision: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default="main",
    )
    embedding_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    vector_format: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="float32_le",
    )
    is_normalized: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )
    preprocessing_config: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    chunk: Mapped[DocumentChunk] = relationship(
        "DocumentChunk",
        back_populates="embeddings",
    )

    def __repr__(self) -> str:
        """Return safe metadata representation without binary vector payload."""
        return (
            f"DocumentEmbedding(id={self.id!r}, chunk_id={self.chunk_id!r}, "
            f"model={self.embedding_model!r}, dim={self.embedding_dimension!r})"
        )
