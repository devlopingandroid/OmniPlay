"""Pydantic v2 schemas for developer API key creation and listing."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from backend.core.security import SUPPORTED_API_SCOPES


class APIKeyCreateRequest(BaseModel):
    """Payload to issue a scoped developer API key."""

    name: str = Field(..., min_length=1, max_length=100)
    scopes: list[str] = Field(default_factory=lambda: sorted(SUPPORTED_API_SCOPES))
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("API key name must not be empty.")
        return trimmed

    @field_validator("scopes")
    @classmethod
    def _validate_scopes(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("At least one scope must be provided.")
        cleaned: list[str] = []
        seen: set[str] = set()
        for scope in value:
            norm = scope.strip()
            if norm not in SUPPORTED_API_SCOPES:
                raise ValueError(
                    f"Unsupported scope '{norm}'. Allowed scopes: {', '.join(sorted(SUPPORTED_API_SCOPES))}."
                )
            if norm not in seen:
                seen.add(norm)
                cleaned.append(norm)
        return cleaned


class APIKeyResponse(BaseModel):
    """Non-secret API key metadata returned in list/get endpoints."""

    id: UUID
    name: str
    key_prefix: str
    scopes: list[str]
    is_active: bool
    created_at: datetime
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None


class APIKeyCreateResponse(APIKeyResponse):
    """API key creation response including the plaintext key once only."""

    api_key: str


class APIKeyListResponse(BaseModel):
    """Collection of developer API keys owned by the current user."""

    items: list[APIKeyResponse]
    total: int
