"""ORM model for encrypted external integration credentials."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from backend.models.base import Base, utc_now

if TYPE_CHECKING:
    from backend.models.tool import Tool
    from backend.models.user import User

SUPPORTED_CREDENTIAL_TYPES = ("bearer", "api_key", "basic")


class ToolCredential(Base):
    """Owner-scoped Fernet-encrypted external API credential (never stores plaintext)."""

    __tablename__ = "tool_credentials"
    __table_args__ = (
        CheckConstraint("length(trim(name)) > 0", name="cred_name_not_empty"),
        CheckConstraint(
            "credential_type IN ('bearer', 'api_key', 'basic')",
            name="cred_type_valid",
        ),
        CheckConstraint("key_version >= 1", name="cred_key_version_positive"),
        UniqueConstraint("owner_id", "name", name="uq_tool_credentials_owner_name"),
        Index("ix_tool_credentials_owner_active", "owner_id", "is_active"),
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
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    credential_type: Mapped[str] = mapped_column(String(32), nullable=False)
    header_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    encrypted_secret: Mapped[str] = mapped_column(Text, nullable=False)
    key_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    secret_mask: Mapped[str] = mapped_column(String(32), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,
    )
    last_rotated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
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

    owner: Mapped[User] = relationship(
        "User",
        back_populates="tool_credentials",
    )
    tools: Mapped[list[Tool]] = relationship(
        "Tool",
        back_populates="credential",
    )

    @validates("credential_type")
    def validate_credential_type(self, _key: str, value: str) -> str:
        """Restrict stored credential types to supported auth schemes."""
        if value not in SUPPORTED_CREDENTIAL_TYPES:
            raise ValueError(
                f"Unsupported credential_type '{value}'. Expected {SUPPORTED_CREDENTIAL_TYPES}."
            )
        return value

    def __repr__(self) -> str:
        """Never include encrypted_secret or plaintext secrets in repr."""
        return (
            f"ToolCredential(id={self.id!r}, owner_id={self.owner_id!r}, "
            f"name={self.name!r}, type={self.credential_type!r}, is_active={self.is_active!r})"
        )
