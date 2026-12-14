"""Pydantic v2 schemas for declarative tools and agent-tool associations."""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

ToolType = Literal["builtin", "http", "webhook"]
ToolRisk = Literal["read_only", "side_effect"]
ToolExecutionPolicy = Literal["confirm_side_effects", "confirm_all", "read_only_only"]


class ToolCreate(BaseModel):
    """Request body for registering a declarative agent tool (`builtin`, `http`, or `webhook`)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "calculate",
                "display_name": "Safe Calculator",
                "description": "Evaluate basic arithmetic expressions.",
                "tool_type": "builtin",
                "risk_classification": "read_only",
                "requires_confirmation": False,
                "parameters_schema": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "minLength": 1, "maxLength": 120}
                    },
                    "required": ["expression"],
                    "additionalProperties": False,
                },
                "execution_config": {"handler_name": "calculate"},
            }
        }
    )

    name: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-z][a-z0-9_]{1,63}$")
    display_name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(..., min_length=1, max_length=500)
    tool_type: ToolType
    parameters_schema: dict[str, Any]
    execution_config: dict[str, Any]
    credential_id: UUID | None = None
    risk_classification: ToolRisk = "side_effect"
    requires_confirmation: bool | None = None
    timeout_seconds: float = Field(default=10.0, ge=0.5, le=30.0)
    is_active: bool = True

    @field_validator("display_name", "description")
    @classmethod
    def strip_text(cls, value: str, info) -> str:
        """Require non-empty trimmed text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must not be empty.")
        return cleaned


class ToolUpdate(BaseModel):
    """Partial update for declarative tool metadata, config, or deactivation."""

    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, min_length=1, max_length=500)
    parameters_schema: dict[str, Any] | None = None
    execution_config: dict[str, Any] | None = None
    credential_id: UUID | None = None
    risk_classification: ToolRisk | None = None
    requires_confirmation: bool | None = None
    timeout_seconds: float | None = Field(default=None, ge=0.5, le=30.0)
    is_active: bool | None = None


class ToolResponse(BaseModel):
    """Serialized declarative tool metadata returned to API clients."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    owner_id: UUID
    name: str
    display_name: str
    description: str
    tool_type: ToolType
    parameters_schema: dict[str, Any]
    execution_config: dict[str, Any]
    credential_id: UUID | None = None
    risk_classification: ToolRisk
    requires_confirmation: bool
    timeout_seconds: float
    is_active: bool
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_orm_tool(cls, obj: Any) -> "ToolResponse":
        """Build typed response cleanly from Tool ORM row JSON columns."""
        return cls(
            id=obj.id,
            owner_id=obj.owner_id,
            name=obj.name,
            display_name=obj.display_name,
            description=obj.description,
            tool_type=obj.tool_type,
            parameters_schema=json.loads(obj.parameters_schema_json),
            execution_config=json.loads(obj.execution_config_json),
            credential_id=obj.credential_id,
            risk_classification=obj.risk_classification,
            requires_confirmation=obj.requires_confirmation,
            timeout_seconds=obj.timeout_seconds,
            is_active=obj.is_active,
            created_at=obj.created_at,
            updated_at=obj.updated_at,
        )


class ToolListResponse(BaseModel):
    """Paginated list of configured tools."""

    items: list[ToolResponse]
    total: int
    limit: int
    offset: int


class AgentToolAttachRequest(BaseModel):
    """Attach an active same-owner tool to an active agent."""

    tool_id: UUID


class AgentToolListResponse(BaseModel):
    """Deterministic list of tools currently attached to an agent."""

    agent_id: UUID
    items: list[ToolResponse]
    total: int


class BuiltinToolSpecResponse(BaseModel):
    """Built-in tool blueprint exposed for quick developer discovery/registration."""

    handler_name: str
    name: str
    display_name: str
    description: str
    risk_classification: ToolRisk
    requires_confirmation: bool
    is_synthetic_demo: bool = False
    parameters_schema: dict[str, Any]
