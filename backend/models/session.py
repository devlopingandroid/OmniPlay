"""ORM model for independent voice conversation sessions."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent import Agent
    from backend.models.message import Message

SESSION_STATUSES = ("active", "completed", "failed", "cancelled")
TERMINAL_SESSION_STATUSES = ("completed", "failed", "cancelled")


class ConversationSession(Base):
    """Independent conversation session linked to a configured agent.

    Foreign-key & deletion policy:
        - `agent_id` uses `ON DELETE RESTRICT` (`nullable=False`) to protect
          historical conversation records from accidental agent deletion;
          inactive agents should be soft-disabled via `Agent.is_active = False`.
        - `messages` uses `ON DELETE CASCADE` so deleting a session cleans up
          its child messages without leaving orphan rows.

    Configuration snapshot policy:
        When created through `session_service.create_session()`, relevant agent
        configuration fields are copied into `snapshot_*` columns so subsequent
        unrelated edits to the parent agent do not alter an ongoing session.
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

    # Immutable per-session agent configuration snapshot
    snapshot_system_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    snapshot_model_profile: Mapped[str | None] = mapped_column(String(32), nullable=True)
    snapshot_llm_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    snapshot_stt_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    snapshot_stt_beam_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    snapshot_tts_model: Mapped[str | None] = mapped_column(String(150), nullable=True)
    snapshot_tts_runtime: Mapped[str | None] = mapped_column(String(20), nullable=True)
    snapshot_voice: Mapped[str | None] = mapped_column(String(100), nullable=True)
    snapshot_language: Mapped[str | None] = mapped_column(String(20), nullable=True)
    snapshot_vocabulary_hints: Mapped[str | None] = mapped_column(Text, nullable=True)
    snapshot_temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    snapshot_max_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    snapshot_rag_enabled: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    snapshot_retrieval_top_k: Mapped[int | None] = mapped_column(Integer, nullable=True)
    snapshot_retrieval_min_similarity: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    snapshot_rag_context_token_budget: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    snapshot_knowledge_response_policy: Mapped[str | None] = mapped_column(
        String(32), nullable=True
    )
    snapshot_tools_enabled: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    snapshot_max_tool_calls_per_turn: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    snapshot_tool_execution_policy: Mapped[str | None] = mapped_column(
        String(32), nullable=True
    )

    agent: Mapped[Agent] = relationship(
        "Agent",
        back_populates="sessions",
    )
    messages: Mapped[list[Message]] = relationship(
        "Message",
        back_populates="session",
        order_by="(Message.sequence_number.asc(), Message.created_at.asc(), Message.id.asc())",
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
