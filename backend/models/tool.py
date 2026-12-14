"""ORM model for owner-scoped callable agent tools (`builtin`, `http`, `webhook`)."""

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
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent_tool import AgentTool
    from backend.models.tool_credential import ToolCredential
    from backend.models.tool_execution import ToolExecution
    from backend.models.user import User

SUPPORTED_TOOL_TYPES = ("builtin", "http", "webhook")
TOOL_RISK_CLASSIFICATIONS = ("read_only", "side_effect")


class Tool(Base):
    """Registered declarative tool configuration (never stores executable source code)."""

    __tablename__ = "tools"
    __table_args__ = (
        CheckConstraint("length(trim(name)) > 0", name="tool_name_not_empty"),
        CheckConstraint("length(trim(display_name)) > 0", name="tool_display_name_not_empty"),
        CheckConstraint(
            "tool_type IN ('builtin', 'http', 'webhook')",
            name="tool_type_valid",
        ),
        CheckConstraint(
            "risk_classification IN ('read_only', 'side_effect')",
            name="tool_risk_valid",
        ),
        CheckConstraint(
            "timeout_seconds >= 0.5 AND timeout_seconds <= 30.0",
            name="tool_timeout_range",
        ),
        UniqueConstraint("owner_id", "name", name="uq_tools_owner_name"),
        Index("ix_tools_owner_type_active", "owner_id", "tool_type", "is_active"),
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
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(String(500), nullable=False)
    tool_type: Mapped[str] = mapped_column(String(20), nullable=False)
    parameters_schema_json: Mapped[str] = mapped_column(Text, nullable=False)
    execution_config_json: Mapped[str] = mapped_column(Text, nullable=False)
    credential_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("tool_credentials.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    risk_classification: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="side_effect",
    )
    requires_confirmation: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )
    timeout_seconds: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=10.0,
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

    owner: Mapped[User] = relationship(
        "User",
        back_populates="tools",
    )
    credential: Mapped[ToolCredential | None] = relationship(
        "ToolCredential",
        back_populates="tools",
    )
    agent_links: Mapped[list[AgentTool]] = relationship(
        "AgentTool",
        back_populates="tool",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    executions: Mapped[list[ToolExecution]] = relationship(
        "ToolExecution",
        back_populates="tool",
        passive_deletes=True,
    )

    @validates("tool_type")
    def validate_tool_type(self, _key: str, value: str) -> str:
        """Ensure tool_type belongs to supported declarative tool backends."""
        if value not in SUPPORTED_TOOL_TYPES:
            raise ValueError(
                f"Unsupported tool_type '{value}'. Expected {SUPPORTED_TOOL_TYPES}."
            )
        return value

    @validates("risk_classification")
    def validate_risk(self, _key: str, value: str) -> str:
        """Enforce explicit risk classification ('read_only' or 'side_effect')."""
        if value not in TOOL_RISK_CLASSIFICATIONS:
            raise ValueError(
                f"Unsupported risk_classification '{value}'. Expected {TOOL_RISK_CLASSIFICATIONS}."
            )
        return value
