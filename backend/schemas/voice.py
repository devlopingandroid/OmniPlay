"""Pydantic v2 metadata schemas for Voice-to-Voice inference documentation."""

from pydantic import BaseModel, Field


class VoiceResponseHeaders(BaseModel):
    """Documents HTTP headers emitted with audio/wav responses from POST /api/v1/voice."""

    X_Agent_Id: str = Field(..., description="UUID of the active agent used.")
    X_STT_Latency_Seconds: str = Field(..., description="Measured Whisper latency.")
    X_LLM_Latency_Seconds: str = Field(..., description="Measured LLM total latency.")
    X_LLM_TTFT_Seconds: str = Field(..., description="Measured LLM time-to-first-token.")
    X_TTS_Latency_Seconds: str = Field(..., description="Measured Kokoro synthesis latency.")
    X_Total_Latency_Seconds: str = Field(..., description="End-to-end pipeline latency.")
    X_Audio_Input_Duration_Seconds: str = Field(..., description="Decoded input WAV duration.")
    X_Audio_Output_Duration_Seconds: str = Field(..., description="Synthesized output WAV duration.")
    X_Audio_Sample_Rate: str = Field(default="24000", description="Output WAV sample rate in Hz.")
