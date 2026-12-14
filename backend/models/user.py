"""ORM model for authenticated Voice AI platform users."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, CheckConstraint, DateTime, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.agent import Agent
    from backend.models.api_key import APIKey
    from backend.models.knowledge_base import KnowledgeBase
    from backend.models.refresh_token import RefreshToken
    from backend.models.tool import Tool
    from backend.models.tool_credential import ToolCredential


class User(Base):
    """Registered or bootstrapped platform user owning agents and credentials."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("length(trim(email)) > 3", name="email_not_empty"),
        CheckConstraint(
            "length(trim(display_name)) > 0",
            name="display_name_not_empty",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
        index=True,
    )
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,
    )
    is_admin: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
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

    agents: Mapped[list[Agent]] = relationship(
        "Agent",
        back_populates="owner",
        passive_deletes=True,
    )
    api_keys: Mapped[list[APIKey]] = relationship(
        "APIKey",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    refresh_tokens: Mapped[list[RefreshToken]] = relationship(
        "RefreshToken",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    knowledge_bases: Mapped[list[KnowledgeBase]] = relationship(
        "KnowledgeBase",
        back_populates="owner",
        passive_deletes=True,
    )
    tools: Mapped[list[Tool]] = relationship(
        "Tool",
        back_populates="owner",
        passive_deletes=True,
    )
    tool_credentials: Mapped[list[ToolCredential]] = relationship(
        "ToolCredential",
        back_populates="owner",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        """Safe representation excluding password_hash."""
        return f"User(id={self.id!r}, email={self.email!r}, is_active={self.is_active!r})"
