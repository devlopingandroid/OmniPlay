"""Pydantic v2 schemas for knowledge bases and agent associations."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _clean_required_text(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty.")
    return stripped


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


class KnowledgeBaseCreate(BaseModel):
    """Request payload for creating a knowledge base."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Ensure non-empty trimmed KB name."""
        return _clean_required_text(value, "name")

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        """Trim optional description cleanly."""
        return _clean_optional_text(value)


class KnowledgeBaseUpdate(BaseModel):
    """Partial update payload for an existing knowledge base."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    is_active: bool | None = None

    @field_validator("name")
    @classmethod
    def validate_optional_name(cls, value: str | None) -> str | None:
        """Strip non-null name and disallow empty values."""
        if value is None:
            return None
        return _clean_required_text(value, "name")

    @field_validator("description")
    @classmethod
    def validate_optional_description(cls, value: str | None) -> str | None:
        """Trim optional description cleanly."""
        return _clean_optional_text(value)

    @model_validator(mode="after")
    def reject_explicit_null_required_fields(self) -> "KnowledgeBaseUpdate":
        """Disallow explicit null for non-nullable fields `name` and `is_active`."""
        for field_name in ("name", "is_active"):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null.")
        return self


class KnowledgeBaseResponse(BaseModel):
    """Serialized knowledge base metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    owner_id: UUID
    name: str
    description: str | None = None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class KnowledgeBaseListResponse(BaseModel):
    """Paginated list of knowledge bases."""

    items: list[KnowledgeBaseResponse]
    total: int
    limit: int
    offset: int


class AgentKnowledgeBaseAttachRequest(BaseModel):
    """Request payload to associate a knowledge base with an agent."""

    knowledge_base_id: UUID = Field(..., description="Active owned Knowledge Base UUID.")


class AgentKnowledgeBaseListResponse(BaseModel):
    """Knowledge bases attached to a given agent."""

    agent_id: UUID
    items: list[KnowledgeBaseResponse]
    total: int
