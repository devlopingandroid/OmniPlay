"""Pydantic v2 schemas for Speech-to-Text endpoints."""

from pydantic import BaseModel, ConfigDict, Field


class STTResponse(BaseModel):
    """Response returned by POST /api/v1/stt."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Hello, my name is Yash.",
                "language": "en",
                "audio_duration_seconds": 3.2,
                "processing_time_seconds": 1.4,
                "model": "small",
            }
        }
    )

    text: str = Field(..., description="Recognized speech transcript.")
    language: str = Field(..., description="Language code used or detected.")
    audio_duration_seconds: float = Field(
        ...,
        ge=0.0,
        description="Decoded input audio duration in seconds.",
    )
    processing_time_seconds: float = Field(
        ...,
        ge=0.0,
        description="Measured Faster Whisper inference latency in seconds.",
    )
    model: str = Field(..., description="Faster Whisper model identifier.")
