"""Pydantic v2 schemas for conversation messages."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.schemas.rag import KnowledgeSource

MessageRole = Literal["user", "assistant", "system"]


class MessageCreate(BaseModel):
    """Schema for appending a message to a conversation session."""

    session_id: UUID
    role: MessageRole
    content: str = Field(..., min_length=1)

    @field_validator("content")
    @classmethod
    def validate_non_empty_content(cls, value: str) -> str:
        """Reject whitespace-only message content."""
        if not value.strip():
            raise ValueError("content must not be empty.")
        return value


class MessageResponse(BaseModel):
    """Serialized representation of a persisted conversation message."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    session_id: UUID
    sequence_number: int = 0
    role: MessageRole
    content: str
    sources: list[KnowledgeSource] | None = None
    created_at: datetime


class MessageListResponse(BaseModel):
    """Paginated chronological message history for a conversation session."""

    session_id: UUID
    items: list[MessageResponse]
    total: int
    limit: int
    offset: int
