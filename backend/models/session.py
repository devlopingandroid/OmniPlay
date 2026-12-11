"""ORM model for independent voice conversation sessions."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent import Agent
    from backend.models.message import Message

SESSION_STATUSES = ("active", "completed", "failed", "cancelled")


class ConversationSession(Base):
    """Independent conversation session linked to a configured agent.

    Foreign-key & deletion policy:
        - `agent_id` uses `ON DELETE RESTRICT` (`nullable=False`) to protect
          historical conversation records from accidental agent deletion;
          inactive agents should be soft-disabled via `Agent.is_active = False`.
        - `messages` uses `ON DELETE CASCADE` so deleting a session cleans up
          its child messages without leaving orphan rows.
    """

    __tablename__ = "sessions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'completed', 'failed', 'cancelled')",
            name="valid_status",
        ),
        Index("ix_sessions_agent_id_started_at", "agent_id", "started_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("agents.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="active",
        index=True,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )
    ended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    agent: Mapped[Agent] = relationship(
        "Agent",
        back_populates="sessions",
    )
    messages: Mapped[list[Message]] = relationship(
        "Message",
        back_populates="session",
        order_by="Message.created_at.asc()",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @validates("status")
    def validate_status(self, _key: str, value: str) -> str:
        """Ensure session status belongs to the supported lifecycle states."""
        if value not in SESSION_STATUSES:
            raise ValueError(
                f"Invalid session status {value!r}. "
                f"Expected one of {SESSION_STATUSES}."
            )
        return value
