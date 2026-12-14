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
from backend.schemas.api_key import (
    APIKeyCreateRequest,
    APIKeyCreateResponse,
    APIKeyListResponse,
    APIKeyResponse,
)
from backend.schemas.auth import (
    LogoutResponse,
    RefreshTokenRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
    VoiceTicketResponse,
)
from backend.schemas.chat import ChatMetrics, ChatRequest, ChatResponse
from backend.schemas.document import (
    DocumentChunkListResponse,
    DocumentChunkResponse,
    DocumentListResponse,
    DocumentProcessResponse,
    DocumentResponse,
    DocumentStatusResponse,
)
from backend.schemas.knowledge_base import (
    AgentKnowledgeBaseAttachRequest,
    AgentKnowledgeBaseListResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseListResponse,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
)
from backend.schemas.message import (
    MessageCreate,
    MessageListResponse,
    MessageResponse,
    MessageRole,
)
from backend.schemas.session import (
    ContextSummary,
    SessionChatRequest,
    SessionChatResponse,
    SessionCreate,
    SessionEndRequest,
    SessionEndStatus,
    SessionListResponse,
    SessionResponse,
    SessionStatus,
)
from backend.schemas.stt import STTResponse
from backend.schemas.tool import (
    AgentToolAttachRequest,
    AgentToolListResponse,
    BuiltinToolSpecResponse,
    ToolCreate,
    ToolListResponse,
    ToolResponse,
    ToolUpdate,
)
from backend.schemas.tool_credential import (
    ToolCredentialCreate,
    ToolCredentialListResponse,
    ToolCredentialResponse,
    ToolCredentialUpdate,
)
from backend.schemas.tool_execution import (
    PendingConfirmationSummary,
    ToolConfirmationDecisionRequest,
    ToolExecutionListResponse,
    ToolExecutionResponse,
    ToolTurnTelemetry,
)
from backend.schemas.tts import TTSRequest
from backend.schemas.voice import VoiceResponseHeaders
from backend.schemas.websocket import (
    AudioFormatSpec,
    ClientControlMessage,
    ClientControlType,
    WebSocketErrorPayload,
    WebSocketReadyPayload,
)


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
    warmed_up: bool | None = None
    dimension: int | None = None
    revision: str | None = None
    multilingual: bool | None = None
    load_time_seconds: float | None = None
    warmup_time_seconds: float | None = None
    error: str | None = None


class ModelsHealthResponse(BaseModel):
    """Live model readiness report without triggering lazy model loads."""

    overall_status: str
    cold_init_total_seconds: float | None = None
    ollama: OllamaHealthInfo
    models: dict[str, RuntimeModelStatus]
    ingestion_queue: dict[str, Any] | None = None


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


class ModelProfileEntry(BaseModel):
    """Named model-profile preset exposed by the model catalogue."""

    id: str
    display_name: str
    description: str
    is_default: bool = False
    stt_model: str
    stt_beam_size: int
    llm_model: str
    tts_model: str
    tts_runtime: str
    multilingual_stt_supported: bool
    stt_supported_languages: list[str]
    tts_supported_languages: list[str]
    tts_hindi_supported: bool = False
    notes: str


class ModelsCatalogueResponse(BaseModel):
    """Structured catalogue of configured local AI models and profiles."""

    availability_verified: bool = False
    note: str
    default_profile: str = "fast"
    profiles: list[ModelProfileEntry] = Field(default_factory=list)
    models: list[ModelCatalogueEntry]


__all__ = [
    "AgentBase",
    "AgentCreate",
    "AgentListResponse",
    "AgentResponse",
    "AgentUpdate",
    "APIKeyCreateRequest",
    "APIKeyCreateResponse",
    "APIKeyListResponse",
    "APIKeyResponse",
    "AgentKnowledgeBaseAttachRequest",
    "AgentKnowledgeBaseListResponse",
    "AgentToolAttachRequest",
    "AgentToolListResponse",
    "AudioFormatSpec",
    "BuiltinToolSpecResponse",
    "ChatMetrics",
    "ChatRequest",
    "ChatResponse",
    "ClientControlMessage",
    "ClientControlType",
    "ContextSummary",
    "DocumentChunkListResponse",
    "DocumentChunkResponse",
    "DocumentListResponse",
    "DocumentProcessResponse",
    "DocumentResponse",
    "DocumentStatusResponse",
    "HealthResponse",
    "KnowledgeBaseCreate",
    "KnowledgeBaseListResponse",
    "KnowledgeBaseResponse",
    "KnowledgeBaseUpdate",
    "LogoutResponse",
    "MessageCreate",
    "MessageListResponse",
    "MessageResponse",
    "MessageRole",
    "ModelCatalogueEntry",
    "ModelProfileEntry",
    "ModelsCatalogueResponse",
    "ModelsHealthResponse",
    "OllamaHealthInfo",
    "PendingConfirmationSummary",
    "ReadinessResponse",
    "RefreshTokenRequest",
    "RootResponse",
    "RuntimeModelStatus",
    "STTResponse",
    "SessionChatRequest",
    "SessionChatResponse",
    "SessionCreate",
    "SessionEndRequest",
    "SessionEndStatus",
    "SessionListResponse",
    "SessionResponse",
    "SessionStatus",
    "TTSRequest",
    "TokenResponse",
    "ToolConfirmationDecisionRequest",
    "ToolCreate",
    "ToolCredentialCreate",
    "ToolCredentialListResponse",
    "ToolCredentialResponse",
    "ToolCredentialUpdate",
    "ToolExecutionListResponse",
    "ToolExecutionResponse",
    "ToolListResponse",
    "ToolResponse",
    "ToolTurnTelemetry",
    "ToolUpdate",
    "UserLoginRequest",
    "UserRegisterRequest",
    "UserResponse",
    "VoiceResponseHeaders",
    "VoiceTicketResponse",
    "WebSocketErrorPayload",
    "WebSocketReadyPayload",
]
