"""Pydantic v2 schemas for Phase 5.4 semantic search endpoints and metrics."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SemanticSearchRequest(BaseModel):
    """Request body for semantic vector search against a KB or agent."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What is the annual course fee?",
                "top_k": 3,
            }
        }
    )

    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        """Normalize spacing and reject whitespace-only queries."""
        cleaned = " ".join((value or "").split()).strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class RetrievedChunkResult(BaseModel):
    """Single authorized, threshold-filtered document passage returned from search."""

    knowledge_base_id: UUID
    document_id: UUID
    document_name: str
    chunk_id: UUID
    chunk_index: int = Field(..., ge=0)
    page_start: int | None = None
    page_end: int | None = None
    section_heading: str | None = None
    text: str
    similarity_score: float = Field(..., ge=-1.0, le=1.0)


class RetrievalMetrics(BaseModel):
    """Measured retrieval timings and candidate counts (no fabricated confidences)."""

    filtering_latency_seconds: float = Field(..., ge=0.0)
    embedding_latency_seconds: float = Field(..., ge=0.0)
    search_latency_seconds: float = Field(..., ge=0.0)
    total_retrieval_latency_seconds: float = Field(..., ge=0.0)
    candidate_chunk_count: int = Field(..., ge=0)
    selected_chunk_count: int = Field(..., ge=0)
    retrieved_tokens_estimate: int = Field(..., ge=0)
    cache_hit: bool = False


class SemanticSearchResponse(BaseModel):
    """Response returned by KB and agent semantic search endpoints."""

    query: str
    results: list[RetrievedChunkResult]
    metrics: RetrievalMetrics
