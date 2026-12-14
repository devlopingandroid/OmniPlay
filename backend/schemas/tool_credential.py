"""Pydantic v2 schemas for encrypted external API credential management."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CredentialType = Literal["bearer", "api_key", "basic"]


class ToolCredentialCreate(BaseModel):
    """Request body to store a new encrypted integration credential."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "Northstar CRM API Key",
                "credential_type": "bearer",
                "secret": "ns_live_example_token_1234",
            }
        }
    )

    name: str = Field(..., min_length=1, max_length=100)
    credential_type: CredentialType
    header_name: str | None = Field(default=None, max_length=80)
    secret: str = Field(..., min_length=1, max_length=4096)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Strip whitespace and require non-empty credential name."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Credential name must not be empty.")
        return cleaned

    @field_validator("secret")
    @classmethod
    def validate_secret(cls, value: str) -> str:
        """Reject whitespace-only or newline-injected secrets."""
        if not value or not value.strip():
            raise ValueError("Credential secret must not be empty.")
        if "\r" in value or "\n" in value or "\x00" in value:
            raise ValueError("Credential secret contains invalid control characters.")
        return value

    @field_validator("header_name")
    @classmethod
    def validate_header_name(cls, value: str | None) -> str | None:
        """Enforce safe HTTP header token syntax when custom header is specified."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if any(c in cleaned for c in ("\r", "\n", "\x00", ":", " ")):
            raise ValueError("Invalid HTTP header name.")
        return cleaned

    @model_validator(mode="after")
    def validate_type_header(self) -> "ToolCredentialCreate":
        """Require header_name for `api_key` and disallow secret colon ambiguity for basic."""
        if self.credential_type == "api_key" and not self.header_name:
            self.header_name = "X-API-Key"
        if self.credential_type == "basic" and ":" not in self.secret:
            raise ValueError(
                "Basic credentials must be formatted as 'username:password'."
            )
        return self


class ToolCredentialUpdate(BaseModel):
    """Partial update supporting secret rotation, header rename, or revocation."""

    name: str | None = Field(default=None, min_length=1, max_length=100)
    header_name: str | None = Field(default=None, max_length=80)
    secret: str | None = Field(default=None, min_length=1, max_length=4096)
    is_active: bool | None = None

    @field_validator("name")
    @classmethod
    def validate_opt_name(cls, value: str | None) -> str | None:
        """Reject blank names when supplied."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Credential name must not be empty.")
        return cleaned

    @field_validator("secret")
    @classmethod
    def validate_opt_secret(cls, value: str | None) -> str | None:
        """Reject invalid control characters on secret rotation."""
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Credential secret must not be empty.")
        if "\r" in value or "\n" in value or "\x00" in value:
            raise ValueError("Credential secret contains invalid control characters.")
        return value


class ToolCredentialResponse(BaseModel):
    """Sanitized credential metadata returned by APIs (plaintext NEVER returned)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    owner_id: UUID
    name: str
    credential_type: CredentialType
    header_name: str | None = None
    secret_mask: str
    key_version: int
    is_active: bool
    last_rotated_at: datetime | None = None
    revoked_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ToolCredentialListResponse(BaseModel):
    """Paginated list of sanitized integration credentials."""

    items: list[ToolCredentialResponse]
    total: int
    limit: int
    offset: int
