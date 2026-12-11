"""Pydantic v2 schemas for conversation sessions."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

SessionStatus = Literal["active", "completed", "failed", "cancelled"]


class SessionCreate(BaseModel):
    """Schema for initiating a conversation session."""

    agent_id: UUID
    status: SessionStatus = "active"


class SessionResponse(BaseModel):
    """Serialized representation of a persisted conversation session."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    agent_id: UUID
    status: SessionStatus
    started_at: datetime
    ended_at: datetime | None = None
