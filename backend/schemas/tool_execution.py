"""Pydantic v2 schemas for tool execution logs, confirmation APIs, and orchestration metrics."""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

ToolExecutionStatus = Literal[
    "requested",
    "validating",
    "awaiting_confirmation",
    "approved",
    "executing",
    "succeeded",
    "failed",
    "rejected",
    "cancelled",
    "expired",
    "unknown_outcome",
]

ConfirmationStatus = Literal[
    "not_required",
    "pending",
    "confirmed",
    "rejected",
    "expired",
    "cancelled",
]


class ToolExecutionResponse(BaseModel):
    """Sanitized audit record for a single tool invocation or confirmation request."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    owner_id: UUID
    agent_id: UUID
    session_id: UUID | None = None
    tool_id: UUID | None = None
    tool_name: str
    tool_call_id: str
    turn_id: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    arguments_hash: str
    status: ToolExecutionStatus
    confirmation_status: ConfirmationStatus
    confirmation_summary: str | None = None
    confirmation_expires_at: datetime | None = None
    confirmed_by_user_id: UUID | None = None
    confirmed_at: datetime | None = None
    idempotency_key: str | None = None
    result: dict[str, Any] | list[Any] | str | None = None
    error_message: str | None = None
    execution_duration_seconds: float | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_orm_execution(cls, row: Any) -> "ToolExecutionResponse":
        """Deserialize sanitized JSON argument and result fields cleanly."""
        try:
            parsed_args = json.loads(row.arguments_json) if row.arguments_json else {}
        except Exception:
            parsed_args = {}
        try:
            parsed_res = json.loads(row.result_json) if row.result_json else None
        except Exception:
            parsed_res = row.result_json
        return cls(
            id=row.id,
            owner_id=row.owner_id,
            agent_id=row.agent_id,
            session_id=row.session_id,
            tool_id=row.tool_id,
            tool_name=row.tool_name,
            tool_call_id=row.tool_call_id,
            turn_id=row.turn_id,
            arguments=parsed_args if isinstance(parsed_args, dict) else {},
            arguments_hash=row.arguments_hash,
            status=row.status,
            confirmation_status=row.confirmation_status,
            confirmation_summary=row.confirmation_summary,
            confirmation_expires_at=row.confirmation_expires_at,
            confirmed_by_user_id=row.confirmed_by_user_id,
            confirmed_at=row.confirmed_at,
            idempotency_key=row.idempotency_key,
            result=parsed_res,
            error_message=row.error_message,
            execution_duration_seconds=row.execution_duration_seconds,
            started_at=row.started_at,
            completed_at=row.completed_at,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


class ToolExecutionListResponse(BaseModel):
    """Paginated list of tool execution audit records."""

    items: list[ToolExecutionResponse]
    total: int
    limit: int
    offset: int


class ToolConfirmationDecisionRequest(BaseModel):
    """Optional confirmation or rejection audit note binding to exact arguments_hash if supplied."""

    reason: str | None = Field(default=None, max_length=300)
    expected_arguments_hash: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
        description="Optional SHA-256 hash check guaranteeing client approved exact validated args.",
    )


class PendingConfirmationSummary(BaseModel):
    """Structured pending confirmation returned to chat/voice clients for explicit approval."""

    execution_id: UUID
    tool_id: UUID | None = None
    tool_name: str
    tool_call_id: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    arguments_hash: str
    summary: str
    expires_at: datetime | None = None
    session_id: UUID | None = None
    agent_id: UUID


class ToolTurnTelemetry(BaseModel):
    """Measured latency and outcome counters for tool orchestration within one turn."""

    tools_enabled: bool = False
    policy: str = "confirm_side_effects"
    tool_decision_latency_seconds: float = Field(default=0.0, ge=0.0)
    tool_validation_latency_seconds: float = Field(default=0.0, ge=0.0)
    tool_auth_check_latency_seconds: float = Field(default=0.0, ge=0.0)
    tool_execution_latency_seconds: float = Field(default=0.0, ge=0.0)
    tool_result_processing_latency_seconds: float = Field(default=0.0, ge=0.0)
    additional_llm_latency_seconds: float = Field(default=0.0, ge=0.0)
    agent_orchestration_latency_seconds: float = Field(default=0.0, ge=0.0)
    calls_attempted: int = Field(default=0, ge=0)
    calls_succeeded: int = Field(default=0, ge=0)
    calls_failed: int = Field(default=0, ge=0)
    confirmations_pending: int = Field(default=0, ge=0)
