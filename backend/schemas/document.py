"""Pydantic v2 schemas for document uploads, metadata, status, and chunks."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    """Serialized metadata for an uploaded knowledge document (no private paths exposed)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    knowledge_base_id: UUID
    original_filename: str
    storage_key: str
    file_type: str
    file_size: int
    sha256_hash: str
    status: str
    processing_error: str | None = None
    page_count: int | None = None
    character_count: int
    chunk_count: int
    embedded_chunk_count: int
    ingestion_version: int
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None


class DocumentListResponse(BaseModel):
    """Paginated list of documents within a knowledge base."""

    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DocumentStatusResponse(BaseModel):
    """Detailed ingestion progress and processing timestamps for a document."""

    document_id: UUID
    knowledge_base_id: UUID
    status: str
    page_count: int | None = None
    character_count: int
    chunk_count: int
    embedded_chunk_count: int
    processing_error: str | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None


class DocumentProcessResponse(BaseModel):
    """Response returned when enqueueing document extraction/chunking/embedding."""

    document_id: UUID
    status: str
    queued: bool
    message: str


class DocumentChunkResponse(BaseModel):
    """Serialized chunk record returned by chunk inspection APIs."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    chunk_index: int
    chunk_text: str
    token_count: int
    character_count: int
    page_start: int | None = None
    page_end: int | None = None
    section_heading: str | None = None
    content_hash: str
    created_at: datetime


class DocumentChunkListResponse(BaseModel):
    """Paginated list of extracted and chunked document segments."""

    document_id: UUID
    items: list[DocumentChunkResponse]
    total: int
    limit: int
    offset: int
