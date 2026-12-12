"""Pydantic v2 schemas for user authentication, tokens, and session tickets."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class UserRegisterRequest(BaseModel):
    """Request payload for registering a new user account."""

    email: str = Field(..., min_length=4, max_length=255)
    display_name: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("display_name")
    @classmethod
    def _validate_display_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Display name must not be empty.")
        return trimmed


class UserLoginRequest(BaseModel):
    """Request payload for authenticating a user with email and password."""

    email: str = Field(..., min_length=4, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class RefreshTokenRequest(BaseModel):
    """Optional JSON body containing a refresh token when cookies are not used."""

    refresh_token: str | None = Field(default=None, min_length=10, max_length=512)


class UserResponse(BaseModel):
    """Public profile returned for authenticated users."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    display_name: str
    is_active: bool
    is_admin: bool
    created_at: datetime
    updated_at: datetime


class TokenResponse(BaseModel):
    """Access and refresh token response returned after login or refresh."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    refresh_token: str | None = None
    user: UserResponse


class LogoutResponse(BaseModel):
    """Confirmation returned after refresh token revocation."""

    status: str = "logged_out"


class VoiceTicketResponse(BaseModel):
    """Short-lived single-use credential for WebSocket voice connections."""

    ticket: str
    token_type: str = "voice_ticket"
    session_id: UUID
    agent_id: UUID
    expires_in: int
    expires_at: datetime
