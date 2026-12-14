"""End-to-end Voice-to-Voice inference REST API endpoint."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.dependencies import Principal, require_scopes
from backend.services.agent_orchestrator import tool_http_headers_from_metrics
from backend.services.agent_service import AgentNotFoundError, AgentServiceError
from backend.services.llm_service import (
    InactiveAgentError,
    UnsupportedAgentConfigError,
    load_active_agent_snapshot,
)
from backend.services.model_manager import (
    InferenceCapacityError,
    ModelInitializationError,
    ModelManager,
    ModelUnavailableError,
    get_model_manager,
)
from backend.services.rag_service import rag_http_headers_from_metrics
from backend.services.stt_service import (
    UnsupportedLanguageError,
    UploadTooLargeError,
    read_validated_upload,
)
from backend.services.voice_service import EmptyTranscriptionError, execute_voice_pipeline
from engine.stt import AudioDurationExceededError, InvalidAudioError

logger = logging.getLogger("voice_ai_platform.routes.voice")

router = APIRouter(tags=["Voice Inference"])


@router.post(
    "/voice",
    status_code=status.HTTP_200_OK,
    response_class=Response,
    summary="Execute end-to-end voice-to-voice inference for an agent",
    description=(
        "Accepts multipart/form-data containing `agent_id` and a WAV `audio` file "
        "(max 10 MB, max 30s), runs Faster Whisper STT -> agent-configured Ollama LLM "
        "-> Kokoro TTS in memory without accessing server audio hardware, and returns "
        "24 kHz WAV audio (`audio/wav`) with stage latency headers."
    ),
    responses={
        status.HTTP_200_OK: {
            "content": {"audio/wav": {}},
            "description": "Synthesized agent response WAV audio.",
            "headers": {
                "X-Agent-Id": {"schema": {"type": "string"}},
                "X-STT-Latency-Seconds": {"schema": {"type": "string"}},
                "X-LLM-Latency-Seconds": {"schema": {"type": "string"}},
                "X-LLM-TTFT-Seconds": {"schema": {"type": "string"}},
                "X-TTS-Latency-Seconds": {"schema": {"type": "string"}},
                "X-Total-Latency-Seconds": {"schema": {"type": "string"}},
                "X-Audio-Input-Duration-Seconds": {"schema": {"type": "string"}},
                "X-Audio-Output-Duration-Seconds": {"schema": {"type": "string"}},
                "X-Audio-Sample-Rate": {"schema": {"type": "string"}},
            },
        },
        status.HTTP_404_NOT_FOUND: {"description": "Agent not found."},
        413: {"description": "Uploaded audio exceeds maximum permitted size."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": (
                "Inactive agent, invalid/corrupted WAV audio, duration exceeded, "
                "empty transcription, or unsupported agent model/voice."
            ),
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "Inference capacity exceeded.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "STT, LLM, or TTS service unavailable or failed to initialize.",
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "description": "Voice inference pipeline timed out.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected internal server error.",
        },
    },
)
async def voice_inference_endpoint(
    agent_id: UUID = Form(..., description="Active Voice AI agent UUID."),
    audio: UploadFile = File(
        ...,
        description="WAV audio file (RIFF/WAVE, up to 10 MB and 30 seconds).",
    ),
    principal: Principal = Depends(require_scopes("inference:execute")),
    db: Session = Depends(get_db),
    model_manager: ModelManager = Depends(get_model_manager),
) -> Response:
    """Execute Uploaded WAV -> STT -> Agent LLM -> TTS -> WAV Response."""
    try:
        db_bind = db.get_bind()
        agent = load_active_agent_snapshot(
            db,
            agent_id,
            model_manager.settings,
            owner_id=principal.user_id,
        )
        raw_bytes = await read_validated_upload(
            audio,
            max_bytes=model_manager.settings.MAX_UPLOAD_AUDIO_BYTES,
        )
        wav_bytes, metrics = await execute_voice_pipeline(
            model_manager,
            agent,
            raw_bytes,
            db_bind=db_bind,
            owner_id=principal.user_id,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (
        InactiveAgentError,
        UnsupportedAgentConfigError,
        UnsupportedLanguageError,
        InvalidAudioError,
        AudioDurationExceededError,
        EmptyTranscriptionError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load agent configuration.",
        ) from exc
    except InferenceCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except (ModelInitializationError, ModelUnavailableError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Voice inference pipeline timed out.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during voice inference.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error during voice inference.",
        ) from exc

    headers = {
        "X-Agent-Id": str(agent.id),
        "X-STT-Latency-Seconds": f"{metrics['stt_latency_seconds']:.4f}",
        "X-LLM-Latency-Seconds": f"{metrics['llm_latency_seconds']:.4f}",
        "X-LLM-TTFT-Seconds": f"{metrics['llm_ttft_seconds']:.4f}",
        "X-TTS-Latency-Seconds": f"{metrics['tts_latency_seconds']:.4f}",
        "X-Total-Latency-Seconds": f"{metrics['total_latency_seconds']:.4f}",
        "X-Audio-Input-Duration-Seconds": f"{metrics['input_duration_seconds']:.4f}",
        "X-Audio-Output-Duration-Seconds": f"{metrics['output_duration_seconds']:.4f}",
        "X-Audio-Sample-Rate": str(metrics["sample_rate"]),
        **rag_http_headers_from_metrics(metrics),
        **tool_http_headers_from_metrics(metrics),
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
