"""ORM model for tool execution history, confirmation state, and audit logging."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent import Agent
    from backend.models.session import ConversationSession
    from backend.models.tool import Tool
    from backend.models.user import User

TOOL_EXECUTION_STATUSES = (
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
)

CONFIRMATION_STATUSES = (
    "not_required",
    "pending",
    "confirmed",
    "rejected",
    "expired",
    "cancelled",
)

VALID_TOOL_EXECUTION_TRANSITIONS: dict[str, frozenset[str]] = {
    "requested": frozenset({"validating", "rejected", "failed", "cancelled"}),
    "validating": frozenset({"awaiting_confirmation", "executing", "rejected", "failed", "cancelled"}),
    "awaiting_confirmation": frozenset({"approved", "rejected", "cancelled", "expired"}),
    "approved": frozenset({"executing", "failed", "cancelled"}),
    "executing": frozenset({"succeeded", "failed", "unknown_outcome", "cancelled"}),
    "succeeded": frozenset(),
    "failed": frozenset(),
    "rejected": frozenset(),
    "cancelled": frozenset(),
    "expired": frozenset(),
    "unknown_outcome": frozenset(),
}


def validate_tool_execution_transition(current_status: str, target_status: str) -> None:
    """Enforce deterministic state machine transitions on ToolExecution rows."""
    if target_status not in TOOL_EXECUTION_STATUSES:
        raise ValueError(f"Unsupported tool execution status '{target_status}'.")
    if current_status == target_status:
        return
    allowed = VALID_TOOL_EXECUTION_TRANSITIONS.get(current_status, frozenset())
    if target_status not in allowed:
        raise ValueError(
            f"Invalid tool execution status transition '{current_status}' -> '{target_status}'."
        )


class ToolExecution(Base):
    """Sanitized execution log and single-use confirmation binding for a tool invocation."""

    __tablename__ = "tool_executions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('requested', 'validating', 'awaiting_confirmation', 'approved', "
            "'executing', 'succeeded', 'failed', 'rejected', 'cancelled', 'expired', 'unknown_outcome')",
            name="tool_exec_status_valid",
        ),
        CheckConstraint(
            "confirmation_status IN ('not_required', 'pending', 'confirmed', 'rejected', 'expired', 'cancelled')",
            name="tool_exec_confirm_status_valid",
        ),
        Index("ix_tool_exec_owner_created", "owner_id", "created_at"),
        Index("ix_tool_exec_session_created", "session_id", "created_at"),
        Index("ix_tool_exec_agent_status", "agent_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    owner_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("agents.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    tool_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tools.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_call_id: Mapped[str] = mapped_column(String(128), nullable=False)
    turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    arguments_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    arguments_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="requested")
    confirmation_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="not_required",
    )
    confirmation_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    confirmation_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    confirmed_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        nullable=True,
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    execution_duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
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

    owner: Mapped[User] = relationship("User")
    agent: Mapped[Agent] = relationship("Agent")
    session: Mapped[ConversationSession | None] = relationship("ConversationSession")
    tool: Mapped[Tool | None] = relationship("Tool", back_populates="executions")

    @validates("status")
    def validate_status(self, _key: str, value: str) -> str:
        """Ensure status belongs to defined execution lifecycle."""
        if value not in TOOL_EXECUTION_STATUSES:
            raise ValueError(f"Invalid execution status '{value}'.")
        return value

    @validates("confirmation_status")
    def validate_confirmation_status(self, _key: str, value: str) -> str:
        """Ensure confirmation_status belongs to supported confirmation states."""
        if value not in CONFIRMATION_STATUSES:
            raise ValueError(f"Invalid confirmation_status '{value}'.")
        return value
