"""ORM model for chronological conversation message history."""

from __future__ import annotations

import uuid
from datetime import datetime
import json
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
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
    from backend.models.session import ConversationSession

MESSAGE_ROLES = ("user", "assistant", "system")


class Message(Base):
    """Single text turn belonging to a conversation session.

    Raw microphone recordings and synthesized audio blobs are intentionally
    excluded from relational storage. `sequence_number` provides deterministic
    per-session ordering even when multiple rows share identical timestamps.
    """

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant', 'system')",
            name="valid_role",
        ),
        Index("ix_messages_session_id_created_at", "session_id", "created_at"),
        Index(
            "ix_messages_session_id_sequence_created",
            "session_id",
            "sequence_number",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    sequence_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    session: Mapped[ConversationSession] = relationship(
        "ConversationSession",
        back_populates="messages",
    )

    @property
    def sources(self) -> list[dict[str, Any]] | None:
        """Deserialize compact retrieval provenance metadata when attached to this message."""
        if not self.sources_json:
            return None
        try:
            parsed = json.loads(self.sources_json)
            return parsed if isinstance(parsed, list) else None
        except Exception:
            return None

    @validates("role")
    def validate_role(self, _key: str, value: str) -> str:
        """Ensure message role is one of user, assistant, or system."""
        if value not in MESSAGE_ROLES:
            raise ValueError(
                f"Invalid message role {value!r}. "
                f"Expected one of {MESSAGE_ROLES}."
            )
        return value
