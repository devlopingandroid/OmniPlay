"""Pydantic v2 schemas for conversation sessions and stateful session chat."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.schemas.chat import ChatMetrics
from backend.schemas.rag import KnowledgeSource, RAGTelemetry
from backend.schemas.tool_execution import PendingConfirmationSummary, ToolExecutionResponse, ToolTurnTelemetry

SessionStatus = Literal["active", "completed", "failed", "cancelled"]
SessionEndStatus = Literal["completed", "cancelled"]


class SessionCreate(BaseModel):
    """Schema for initiating an independent conversation session."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "agent_id": "00000000-0000-0000-0000-000000000000",
            }
        }
    )

    agent_id: UUID = Field(..., description="Active Voice AI agent UUID.")
    status: SessionStatus = "active"


class SessionEndRequest(BaseModel):
    """Schema for ending an active conversation session."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "completed",
            }
        }
    )

    status: SessionEndStatus = Field(
        default="completed",
        description="Terminal outcome for the session (`completed` or `cancelled`).",
    )


class SessionResponse(BaseModel):
    """Serialized representation of a persisted conversation session."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    agent_id: UUID
    status: SessionStatus
    started_at: datetime
    ended_at: datetime | None = None
    snapshot_system_prompt: str | None = None
    snapshot_model_profile: str | None = None
    snapshot_llm_model: str | None = None
    snapshot_stt_model: str | None = None
    snapshot_stt_beam_size: int | None = None
    snapshot_tts_model: str | None = None
    snapshot_tts_runtime: str | None = None
    snapshot_voice: str | None = None
    snapshot_language: str | None = None
    snapshot_vocabulary_hints: str | None = None
    snapshot_temperature: float | None = None
    snapshot_max_tokens: int | None = None
    snapshot_rag_enabled: bool | None = None
    snapshot_retrieval_top_k: int | None = None
    snapshot_retrieval_min_similarity: float | None = None
    snapshot_rag_context_token_budget: int | None = None
    snapshot_knowledge_response_policy: str | None = None
    snapshot_tools_enabled: bool | None = None
    snapshot_max_tool_calls_per_turn: int | None = None
    snapshot_tool_execution_policy: str | None = None


class SessionListResponse(BaseModel):
    """Paginated list of conversation sessions."""

    items: list[SessionResponse]
    total: int
    limit: int
    offset: int


class SessionChatRequest(BaseModel):
    """Request body for stateful POST /api/v1/sessions/{session_id}/chat*."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "message": "My name is Yash.",
            }
        }
    )

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User message to append to the active conversation session.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, value: str) -> str:
        """Reject whitespace-only messages."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be empty.")
        return stripped


class ContextSummary(BaseModel):
    """Bounded context construction metadata with conservative token estimates."""

    estimated_prompt_tokens: int = Field(..., ge=0)
    prompt_budget_tokens: int = Field(..., ge=0)
    included_history_messages: int = Field(..., ge=0)
    trimmed_history_messages: int = Field(..., ge=0)
    is_token_count_estimated: bool = True


class SessionChatResponse(BaseModel):
    """Response returned by POST /api/v1/sessions/{session_id}/chat."""

    session_id: UUID
    agent_id: UUID
    response: str
    model: str
    metrics: ChatMetrics
    context: ContextSummary
    sources: list[KnowledgeSource] = Field(default_factory=list)
    rag: RAGTelemetry | None = None
    tool_executions: list[ToolExecutionResponse] = Field(default_factory=list)
    pending_confirmations: list[PendingConfirmationSummary] = Field(default_factory=list)
    tools: ToolTurnTelemetry | None = None
