"""ORM model for owner-scoped knowledge bases."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent_knowledge_base import AgentKnowledgeBase
    from backend.models.document import Document
    from backend.models.user import User


class KnowledgeBase(Base):
    """Owner-scoped container grouping uploaded knowledge documents."""

    __tablename__ = "knowledge_bases"
    __table_args__ = (
        CheckConstraint("length(trim(name)) > 0", name="kb_name_not_empty"),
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
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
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
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    owner: Mapped[User] = relationship(
        "User",
        back_populates="knowledge_bases",
    )
    documents: Mapped[list[Document]] = relationship(
        "Document",
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    agent_links: Mapped[list[AgentKnowledgeBase]] = relationship(
        "AgentKnowledgeBase",
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        """Return safe representation of the KnowledgeBase."""
        return (
            f"KnowledgeBase(id={self.id!r}, owner_id={self.owner_id!r}, "
            f"name={self.name!r}, is_active={self.is_active!r})"
        )
