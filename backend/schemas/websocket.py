"""Pydantic schemas documenting the WebSocket real-time voice protocol."""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

ClientControlType = Literal[
    "auth",
    "start",
    "stop",
    "playback_done",
    "ping",
    "end_session",
]


class ClientControlMessage(BaseModel):
    """JSON control event sent from the browser client over WebSocket."""

    type: ClientControlType
    status: Literal["completed", "cancelled"] = "completed"
    ticket: str | None = None
    turn_id: str | None = None


class AudioFormatSpec(BaseModel):
    """Wire specification for binary PCM frames."""

    encoding: str = "pcm_s16le"
    sample_rate: int
    channels: int = 1
    frame_samples: int | None = None


class WebSocketReadyPayload(BaseModel):
    """Initial server metadata emitted immediately after WebSocket handshake."""

    type: Literal["ready"] = "ready"
    session_id: UUID
    agent_id: UUID
    input_audio_format: AudioFormatSpec
    output_audio_format: AudioFormatSpec
    limits: dict[str, Any] = Field(default_factory=dict)


class WebSocketErrorPayload(BaseModel):
    """Structured error event emitted over WebSocket without leaking internals."""

    type: Literal["error"] = "error"
    session_id: UUID
    turn_id: str | None = None
    code: str
    detail: str
    recoverable: bool = True
