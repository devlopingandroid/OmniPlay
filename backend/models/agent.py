"""ORM model for configurable Voice AI agents."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.core.config import get_settings
from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.session import ConversationSession


def _default_llm_model() -> str:
    return get_settings().LLM_MODEL


def _default_stt_model() -> str:
    return get_settings().STT_MODEL


def _default_tts_model() -> str:
    return get_settings().TTS_MODEL


def _default_tts_voice() -> str:
    return get_settings().TTS_VOICE


class Agent(Base):
    """Configurable AI voice agent stored in the relational database.

    Deletion policy:
        `sessions` references `agents.id` with `ON DELETE RESTRICT` and
        `passive_deletes=True` so historical conversation sessions cannot be
        orphaned or silently deleted when removing an agent. API deletion
        performs soft deactivation (`is_active = False`); reactivate via
        `PATCH /api/v1/agents/{agent_id}` with `{"is_active": true}`.
    """

    __tablename__ = "agents"
    __table_args__ = (
        CheckConstraint(
            "temperature >= 0.0 AND temperature <= 2.0",
            name="temperature_range",
        ),
        CheckConstraint(
            "max_tokens >= 1 AND max_tokens <= 4096",
            name="max_tokens_range",
        ),
        CheckConstraint(
            "length(trim(name)) > 0",
            name="name_not_empty",
        ),
        CheckConstraint(
            "length(trim(system_prompt)) > 0",
            name="system_prompt_not_empty",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    llm_model: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default=_default_llm_model,
    )
    stt_model: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default=_default_stt_model,
    )
    tts_model: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        default=_default_tts_model,
    )
    voice: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default=_default_tts_voice,
    )
    language: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="en",
    )
    temperature: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.3,
    )
    max_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=60,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,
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

    sessions: Mapped[list[ConversationSession]] = relationship(
        "ConversationSession",
        back_populates="agent",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        """Return safe representation without exposing system_prompt."""
        return (
            f"Agent(id={self.id!r}, name={self.name!r}, "
            f"is_active={self.is_active!r})"
        )
