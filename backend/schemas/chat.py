"""Pydantic v2 schemas for stateless AI chat endpoints."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.schemas.rag import KnowledgeSource, RAGTelemetry
from backend.schemas.tool_execution import PendingConfirmationSummary, ToolExecutionResponse, ToolTurnTelemetry


class ChatRequest(BaseModel):
    """Request body for POST /api/v1/chat and POST /api/v1/chat/stream."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "agent_id": "00000000-0000-0000-0000-000000000000",
                "message": "Start my technical interview.",
            }
        }
    )

    agent_id: UUID = Field(..., description="Target active Voice AI agent UUID.")
    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Single-turn user message.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, value: str) -> str:
        """Reject whitespace-only chat messages."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be empty.")
        return stripped


class ChatMetrics(BaseModel):
    """Measured LLM generation latency metrics."""

    ttft_seconds: float = Field(..., ge=0.0)
    total_latency_seconds: float = Field(..., ge=0.0)


class ChatResponse(BaseModel):
    """Stateless AI chat response returned by POST /api/v1/chat."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "agent_id": "00000000-0000-0000-0000-000000000000",
                "response": "What is the difference between a process and a thread?",
                "model": "qwen3:1.7b",
                "metrics": {
                    "ttft_seconds": 0.3,
                    "total_latency_seconds": 0.6,
                },
            }
        }
    )

    agent_id: UUID
    response: str
    model: str
    metrics: ChatMetrics
    sources: list[KnowledgeSource] = Field(default_factory=list)
    rag: RAGTelemetry | None = None
    tool_executions: list[ToolExecutionResponse] = Field(default_factory=list)
    pending_confirmations: list[PendingConfirmationSummary] = Field(default_factory=list)
    tools: ToolTurnTelemetry | None = None
