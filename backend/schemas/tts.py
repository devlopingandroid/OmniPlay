"""Pydantic v2 schemas for Text-to-Speech endpoints."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.core.config import get_settings
from backend.schemas.agent import SUPPORTED_KOKORO_VOICES


class TTSRequest(BaseModel):
    """Request body for POST /api/v1/tts."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Welcome to our Voice AI Platform.",
                "voice": "af_heart",
                "speed": 1.0,
            }
        }
    )

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Plain text to synthesize into speech (1 to 2000 characters).",
    )
    voice: str = Field(
        default="af_heart",
        min_length=1,
        max_length=100,
        description="Supported Kokoro voice identifier.",
    )
    speed: float = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
        description="Speech synthesis speed multiplier (0.5 to 2.0).",
    )

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Reject whitespace-only text inputs."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty.")
        return stripped

    @field_validator("voice")
    @classmethod
    def validate_supported_voice(cls, value: str) -> str:
        """Validate voice selection against supported Kokoro voices."""
        stripped = value.strip()
        allowed = SUPPORTED_KOKORO_VOICES | {get_settings().TTS_VOICE}
        if stripped not in allowed:
            options = ", ".join(sorted(allowed))
            raise ValueError(
                f"Unsupported voice '{stripped}'. Supported values: {options}."
            )
        return stripped
