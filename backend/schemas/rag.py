"""Pydantic v2 schemas for RAG source attribution and retrieval telemetry."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

KnowledgeResponsePolicy = Literal["knowledge_only", "hybrid"]


class KnowledgeSource(BaseModel):
    """Structured retrieved source reference kept separate from spoken assistant text.

    Note:
        Represents document chunks retrieved and supplied to the model context;
        this is retrieval provenance rather than verified claim-level attribution.
    """

    knowledge_base_id: UUID
    document_id: UUID
    document_name: str
    chunk_id: UUID
    page_start: int | None = None
    page_end: int | None = None
    similarity_score: float = Field(..., ge=-1.0, le=1.0)
    snippet: str | None = Field(
        default=None,
        description="Short optional excerpt truncated for UI display (not verbatim full document text).",
    )


class RAGTelemetry(BaseModel):
    """Measured retrieval and RAG context construction telemetry."""

    rag_enabled: bool = False
    policy: KnowledgeResponsePolicy = "knowledge_only"
    retrieval_executed: bool = False
    grounded: bool = False
    status: Literal[
        "disabled",
        "skipped_greeting",
        "skipped_no_knowledge_base",
        "grounded",
        "no_relevant_knowledge",
        "retrieval_failed",
    ] = "disabled"
    query_embedding_latency_seconds: float = Field(default=0.0, ge=0.0)
    vector_search_latency_seconds: float = Field(default=0.0, ge=0.0)
    retrieval_filtering_latency_seconds: float = Field(default=0.0, ge=0.0)
    context_build_latency_seconds: float = Field(default=0.0, ge=0.0)
    total_retrieval_latency_seconds: float = Field(default=0.0, ge=0.0)
    candidate_chunk_count: int = Field(default=0, ge=0)
    selected_chunk_count: int = Field(default=0, ge=0)
    retrieved_context_tokens: int = Field(default=0, ge=0)
    cache_hit: bool = False
    error: str | None = None
