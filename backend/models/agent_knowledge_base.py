"""ORM model for many-to-many associations between agents and knowledge bases."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, Index, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent import Agent
    from backend.models.knowledge_base import KnowledgeBase


class AgentKnowledgeBase(Base):
    """Association row linking an agent to an active same-owner knowledge base."""

    __tablename__ = "agent_knowledge_bases"
    __table_args__ = (
        UniqueConstraint("agent_id", "knowledge_base_id", name="uq_agent_kb_pair"),
        Index("ix_agent_kb_agent_created", "agent_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    agent_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    agent: Mapped[Agent] = relationship(
        "Agent",
        back_populates="knowledge_base_links",
    )
    knowledge_base: Mapped[KnowledgeBase] = relationship(
        "KnowledgeBase",
        back_populates="agent_links",
    )

    def __repr__(self) -> str:
        """Return safe representation of the agent-to-knowledge-base link."""
        return (
            f"AgentKnowledgeBase(agent_id={self.agent_id!r}, "
            f"knowledge_base_id={self.knowledge_base_id!r})"
        )
