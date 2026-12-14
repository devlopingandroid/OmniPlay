"""Pydantic v2 schemas for Agent configuration and API responses."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.core.config import get_settings
from backend.core.profiles import (
    MODEL_PROFILES,
    SUPPORTED_TTS_RUNTIMES,
    base_language_code,
    resolve_profile_spec,
    validate_stt_language_compatibility,
)
from backend.schemas.rag import KnowledgeResponsePolicy
from backend.schemas.tool import ToolExecutionPolicy
from engine.stt import normalize_vocabulary_hints

SUPPORTED_LLM_MODELS = frozenset({
    "qwen3:0.6b",
    "qwen3:1.7b",
    "qwen3:4b",
    "qwen2.5:1.5b",
    "qwen2.5:3b",
})

SUPPORTED_STT_MODELS = frozenset({
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-v3",
})

SUPPORTED_MODEL_PROFILES = frozenset({"fast", "balanced", "high_accuracy", "custom"})

SUPPORTED_TTS_MODELS = frozenset({
    "hexgrad/Kokoro-82M",
})

SUPPORTED_KOKORO_VOICES = frozenset({
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bf_isabella",
    "bm_george",
    "bm_lewis",
    "ff_siwis",
})

_NON_NULL_UPDATE_FIELDS = (
    "name",
    "system_prompt",
    "model_profile",
    "llm_model",
    "stt_model",
    "stt_beam_size",
    "tts_model",
    "tts_runtime",
    "voice",
    "language",
    "temperature",
    "max_tokens",
    "rag_enabled",
    "retrieval_top_k",
    "retrieval_min_similarity",
    "rag_context_token_budget",
    "knowledge_response_policy",
    "tools_enabled",
    "max_tool_calls_per_turn",
    "tool_execution_policy",
    "is_active",
)


def _strip_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty.")
    return stripped


def _validate_supported_choice(
    value: str,
    supported: frozenset[str],
    configured_default: str,
    field_name: str,
) -> str:
    allowed = supported | {configured_default}
    if value not in allowed:
        options = ", ".join(sorted(allowed))
        raise ValueError(
            f"Unsupported {field_name} '{value}'. Supported values: {options}."
        )
    return value


def _validate_model_selections(
    *,
    llm_model: str | None = None,
    stt_model: str | None = None,
    tts_model: str | None = None,
    tts_runtime: str | None = None,
    voice: str | None = None,
) -> None:
    settings = get_settings()
    if llm_model is not None:
        _validate_supported_choice(
            llm_model,
            SUPPORTED_LLM_MODELS,
            settings.LLM_MODEL,
            "llm_model",
        )
    if stt_model is not None:
        _validate_supported_choice(
            stt_model,
            SUPPORTED_STT_MODELS,
            settings.STT_MODEL,
            "stt_model",
        )
    if tts_model is not None:
        _validate_supported_choice(
            tts_model,
            SUPPORTED_TTS_MODELS,
            settings.TTS_MODEL,
            "tts_model",
        )
    if tts_runtime is not None:
        _validate_supported_choice(
            tts_runtime,
            SUPPORTED_TTS_RUNTIMES,
            settings.TTS_RUNTIME,
            "tts_runtime",
        )
    if voice is not None:
        _validate_supported_choice(
            voice,
            SUPPORTED_KOKORO_VOICES,
            settings.TTS_VOICE,
            "voice",
        )


class AgentBase(BaseModel):
    """Shared agent configuration attributes."""

    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = None
    system_prompt: str = Field(..., min_length=1)
    model_profile: str = Field(default="fast", min_length=1, max_length=32)
    llm_model: str = Field(default="qwen3:1.7b", min_length=1, max_length=100)
    stt_model: str = Field(default="base.en", min_length=1, max_length=100)
    stt_beam_size: int = Field(default=1, ge=1, le=5)
    tts_model: str = Field(
        default="hexgrad/Kokoro-82M",
        min_length=1,
        max_length=150,
    )
    tts_runtime: Literal["onnx", "pytorch"] = Field(default="onnx")
    voice: str = Field(default="af_heart", min_length=1, max_length=100)
    language: str = Field(default="en", min_length=1, max_length=20)
    vocabulary_hints: str | None = Field(default=None, max_length=240)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=60, ge=1, le=4096)
    rag_enabled: bool = Field(default=False)
    retrieval_top_k: int = Field(default=3, ge=1, le=10)
    retrieval_min_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
    rag_context_token_budget: int = Field(default=700, ge=100, le=1500)
    knowledge_response_policy: KnowledgeResponsePolicy = Field(default="knowledge_only")
    tools_enabled: bool = Field(default=False)
    max_tool_calls_per_turn: int = Field(default=3, ge=1, le=5)
    tool_execution_policy: ToolExecutionPolicy = Field(default="confirm_side_effects")
    is_active: bool = True

    @field_validator(
        "name",
        "system_prompt",
        "model_profile",
        "llm_model",
        "stt_model",
        "tts_model",
        "voice",
        "language",
    )
    @classmethod
    def validate_non_empty_text(cls, value: str, info) -> str:
        """Strip whitespace and reject empty strings for required text fields."""
        return _strip_non_empty(value, info.field_name)

    @field_validator("vocabulary_hints")
    @classmethod
    def validate_vocabulary_hints(cls, value: str | None) -> str | None:
        """Normalize optional proper-noun/domain vocabulary hints and enforce bounds."""
        return normalize_vocabulary_hints(
            value,
            max_chars=get_settings().STT_MAX_VOCABULARY_CHARS,
        )


class AgentCreate(AgentBase):
    """Schema for creating a new Voice AI agent."""

    model_profile: str | None = Field(default=None, min_length=1, max_length=32)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "AI Interviewer",
                "description": "An AI assistant for technical interviews.",
                "system_prompt": (
                    "You are a technical interviewer. Ask one question at a "
                    "time and provide constructive feedback. Your assistant identity "
                    "is separate from the user's name; if unknown, say so."
                ),
                "model_profile": "fast",
                "llm_model": "qwen3:1.7b",
                "stt_model": "base.en",
                "stt_beam_size": 1,
                "tts_model": "hexgrad/Kokoro-82M",
                "tts_runtime": "onnx",
                "voice": "af_heart",
                "language": "en",
                "vocabulary_hints": None,
                "temperature": 0.3,
                "max_tokens": 60,
            }
        }
    )

    @field_validator("model_profile")
    @classmethod
    def validate_optional_profile(cls, value: str | None) -> str | None:
        """Validate requested model profile name if provided."""
        if value is None:
            return None
        cleaned = _strip_non_empty(value, "model_profile").lower()
        if cleaned not in SUPPORTED_MODEL_PROFILES:
            opts = ", ".join(sorted(SUPPORTED_MODEL_PROFILES))
            raise ValueError(f"Unsupported model_profile '{value}'. Supported: {opts}.")
        return cleaned

    @model_validator(mode="after")
    def validate_supported_models(self) -> "AgentCreate":
        """Validate configured local models, profiles, voices, and language compatibility."""
        effective_stt = self.stt_model
        if self.model_profile in MODEL_PROFILES and "stt_model" not in self.model_fields_set:
            effective_stt = resolve_profile_spec(self.model_profile).stt_model
        elif "stt_model" not in self.model_fields_set and base_language_code(self.language) != "en":
            effective_stt = "small"

        _validate_model_selections(
            llm_model=self.llm_model,
            stt_model=effective_stt,
            tts_model=self.tts_model,
            tts_runtime=self.tts_runtime,
            voice=self.voice,
        )
        validate_stt_language_compatibility(effective_stt, self.language)
        return self


class AgentUpdate(BaseModel):
    """Schema for partial updates to an existing Voice AI agent."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_profile": "balanced",
                "voice": "af_bella",
                "temperature": 0.5,
                "max_tokens": 100,
            }
        }
    )

    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = None
    system_prompt: str | None = Field(default=None, min_length=1)
    model_profile: Literal["fast", "balanced", "high_accuracy", "custom"] | None = None
    llm_model: str | None = Field(default=None, min_length=1, max_length=100)
    stt_model: str | None = Field(default=None, min_length=1, max_length=100)
    stt_beam_size: int | None = Field(default=None, ge=1, le=5)
    tts_model: str | None = Field(default=None, min_length=1, max_length=150)
    tts_runtime: Literal["onnx", "pytorch"] | None = None
    voice: str | None = Field(default=None, min_length=1, max_length=100)
    language: str | None = Field(default=None, min_length=1, max_length=20)
    vocabulary_hints: str | None = Field(default=None, max_length=240)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    rag_enabled: bool | None = None
    retrieval_top_k: int | None = Field(default=None, ge=1, le=10)
    retrieval_min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    rag_context_token_budget: int | None = Field(default=None, ge=100, le=1500)
    knowledge_response_policy: KnowledgeResponsePolicy | None = None
    tools_enabled: bool | None = None
    max_tool_calls_per_turn: int | None = Field(default=None, ge=1, le=5)
    tool_execution_policy: ToolExecutionPolicy | None = None
    is_active: bool | None = None

    @field_validator("vocabulary_hints")
    @classmethod
    def validate_optional_vocabulary_hints(cls, value: str | None) -> str | None:
        """Normalize optional proper-noun/domain vocabulary hints on update."""
        return normalize_vocabulary_hints(
            value,
            max_chars=get_settings().STT_MAX_VOCABULARY_CHARS,
        )

    @field_validator(
        "name",
        "system_prompt",
        "llm_model",
        "stt_model",
        "tts_model",
        "voice",
        "language",
    )
    @classmethod
    def validate_optional_non_empty_text(cls, value: str | None, info) -> str | None:
        """Strip whitespace and reject empty strings when text fields are supplied."""
        if value is None:
            return None
        return _strip_non_empty(value, info.field_name)

    @model_validator(mode="after")
    def validate_partial_update(self) -> "AgentUpdate":
        """Disallow explicit null values for required fields and validate models."""
        for field_name in _NON_NULL_UPDATE_FIELDS:
            if (
                field_name in self.model_fields_set
                and getattr(self, field_name) is None
            ):
                raise ValueError(f"{field_name} cannot be null.")

        _validate_model_selections(
            llm_model=self.llm_model,
            stt_model=self.stt_model,
            tts_model=self.tts_model,
            tts_runtime=self.tts_runtime,
            voice=self.voice,
        )
        effective_stt = self.stt_model
        if effective_stt is None and self.model_profile in MODEL_PROFILES:
            effective_stt = resolve_profile_spec(self.model_profile).stt_model
        if effective_stt is not None and self.language is not None:
            validate_stt_language_compatibility(effective_stt, self.language)
        return self


class AgentResponse(AgentBase):
    """Serialized representation of a persisted Agent."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    created_at: datetime
    updated_at: datetime


class AgentListResponse(BaseModel):
    """Paginated list of configured AI agents."""

    items: list[AgentResponse]
    total: int
    limit: int
    offset: int
