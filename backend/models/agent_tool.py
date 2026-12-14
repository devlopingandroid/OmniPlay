"""Many-to-many association linking authorized agents and same-owner tools."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, Index, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent import Agent
    from backend.models.tool import Tool


class AgentTool(Base):
    """Permitted tool binding attached to a configured Voice AI agent."""

    __tablename__ = "agent_tools"
    __table_args__ = (
        UniqueConstraint("agent_id", "tool_id", name="uq_agent_tools_agent_tool"),
        Index("ix_agent_tools_agent_id", "agent_id"),
        Index("ix_agent_tools_tool_id", "tool_id"),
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
    )
    tool_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tools.id", ondelete="CASCADE"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    agent: Mapped[Agent] = relationship(
        "Agent",
        back_populates="tool_links",
    )
    tool: Mapped[Tool] = relationship(
        "Tool",
        back_populates="agent_links",
    )
