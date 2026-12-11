"""Typed Pydantic response and domain schemas for the Voice AI Platform."""

from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.agent import (
    AgentBase,
    AgentCreate,
    AgentListResponse,
    AgentResponse,
    AgentUpdate,
)
from backend.schemas.chat import ChatMetrics, ChatRequest, ChatResponse
from backend.schemas.message import MessageCreate, MessageResponse, MessageRole
from backend.schemas.session import SessionCreate, SessionResponse, SessionStatus
from backend.schemas.stt import STTResponse
from backend.schemas.tts import TTSRequest
from backend.schemas.voice import VoiceResponseHeaders


class RootResponse(BaseModel):
    """Service overview returned at the root endpoint."""

    name: str
    version: str
    status: str
    documentation: str


class HealthResponse(BaseModel):
    """Application liveness payload without unverified model readiness claims."""

    status: str
    service: str
    version: str
    models_verified: bool = Field(
        default=False,
        description="False until model lifecycle health checks are implemented.",
    )


class ReadinessResponse(BaseModel):
    """Application and database readiness payload."""

    status: str
    service: str
    version: str
    database: str
    models_verified: bool = Field(
        default=False,
        description="False because AI model readiness is not checked here.",
    )


class OllamaHealthInfo(BaseModel):
    """Runtime connectivity and model inventory for local Ollama."""

    reachable: bool
    configured_model: str
    installed: bool
    loaded: bool


class RuntimeModelStatus(BaseModel):
    """Runtime initialization status for a managed AI component."""

    model_id: str
    provider: str
    device: str | None = None
    status: str
    installed: bool | None = None
    loaded: bool | None = None
    error: str | None = None


class ModelsHealthResponse(BaseModel):
    """Live model readiness report without triggering lazy model loads."""

    overall_status: str
    ollama: OllamaHealthInfo
    models: dict[str, RuntimeModelStatus]


class ModelCatalogueEntry(BaseModel):
    """Configured metadata for a single local AI component."""

    component: str
    model_id: str
    display_name: str
    provider: str
    device: str | None = None
    local_inference: bool = True
    availability_verified: bool = False
    runtime_status: str = "configured_not_loaded"
    config: dict[str, Any] = Field(default_factory=dict)


class ModelsCatalogueResponse(BaseModel):
    """Structured catalogue of configured local AI models."""

    availability_verified: bool = False
    note: str
    models: list[ModelCatalogueEntry]


__all__ = [
    "AgentBase",
    "AgentCreate",
    "AgentListResponse",
    "AgentResponse",
    "AgentUpdate",
    "ChatMetrics",
    "ChatRequest",
    "ChatResponse",
    "HealthResponse",
    "MessageCreate",
    "MessageResponse",
    "MessageRole",
    "ModelCatalogueEntry",
    "ModelsCatalogueResponse",
    "ModelsHealthResponse",
    "OllamaHealthInfo",
    "ReadinessResponse",
    "RootResponse",
    "RuntimeModelStatus",
    "STTResponse",
    "SessionCreate",
    "SessionResponse",
    "SessionStatus",
    "TTSRequest",
    "VoiceResponseHeaders",
]
