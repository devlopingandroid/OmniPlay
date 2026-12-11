"""Pydantic v2 schemas for Agent configuration and API responses."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.core.config import get_settings

SUPPORTED_LLM_MODELS = frozenset({
    "qwen3:0.6b",
    "qwen3:1.7b",
    "qwen3:4b",
    "qwen2.5:1.5b",
    "qwen2.5:3b",
})

SUPPORTED_STT_MODELS = frozenset({
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
})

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
    "llm_model",
    "stt_model",
    "tts_model",
    "voice",
    "language",
    "temperature",
    "max_tokens",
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
    llm_model: str = Field(default="qwen3:1.7b", min_length=1, max_length=100)
    stt_model: str = Field(default="small", min_length=1, max_length=100)
    tts_model: str = Field(
        default="hexgrad/Kokoro-82M",
        min_length=1,
        max_length=150,
    )
    voice: str = Field(default="af_heart", min_length=1, max_length=100)
    language: str = Field(default="en", min_length=1, max_length=20)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=60, ge=1, le=4096)
    is_active: bool = True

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
    def validate_non_empty_text(cls, value: str, info) -> str:
        """Strip whitespace and reject empty strings for required text fields."""
        return _strip_non_empty(value, info.field_name)


class AgentCreate(AgentBase):
    """Schema for creating a new Voice AI agent."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "AI Interviewer",
                "description": "An AI assistant for technical interviews.",
                "system_prompt": (
                    "You are a technical interviewer. Ask one question at a "
                    "time and provide constructive feedback."
                ),
                "llm_model": "qwen3:1.7b",
                "stt_model": "small",
                "tts_model": "hexgrad/Kokoro-82M",
                "voice": "af_heart",
                "language": "en",
                "temperature": 0.3,
                "max_tokens": 60,
            }
        }
    )

    @model_validator(mode="after")
    def validate_supported_models(self) -> "AgentCreate":
        """Validate configured local models and voices against supported metadata."""
        _validate_model_selections(
            llm_model=self.llm_model,
            stt_model=self.stt_model,
            tts_model=self.tts_model,
            voice=self.voice,
        )
        return self


class AgentUpdate(BaseModel):
    """Schema for partial updates to an existing Voice AI agent."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "voice": "af_bella",
                "temperature": 0.5,
                "max_tokens": 100,
            }
        }
    )

    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = None
    system_prompt: str | None = Field(default=None, min_length=1)
    llm_model: str | None = Field(default=None, min_length=1, max_length=100)
    stt_model: str | None = Field(default=None, min_length=1, max_length=100)
    tts_model: str | None = Field(default=None, min_length=1, max_length=150)
    voice: str | None = Field(default=None, min_length=1, max_length=100)
    language: str | None = Field(default=None, min_length=1, max_length=20)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    is_active: bool | None = None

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
            voice=self.voice,
        )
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
