"""Text-to-Speech REST API endpoint."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Response, status

from backend.core.dependencies import Principal, require_scopes
from backend.schemas.tts import TTSRequest
from backend.services.model_manager import (
    InferenceCapacityError,
    ModelInitializationError,
    ModelManager,
    get_model_manager,
)
from backend.services.tts_service import synthesize_speech_wav

logger = logging.getLogger("voice_ai_platform.routes.tts")

router = APIRouter(tags=["Text-to-Speech"])


@router.post(
    "/tts",
    status_code=status.HTTP_200_OK,
    response_class=Response,
    summary="Synthesize speech WAV audio from text",
    description=(
        "Generate 24 kHz mono PCM-16 WAV audio (`audio/wav`) in memory using "
        "Kokoro 82M. Measured processing metrics are returned in response headers."
    ),
    responses={
        status.HTTP_200_OK: {
            "content": {"audio/wav": {}},
            "description": "Synthesized WAV audio binary payload.",
            "headers": {
                "X-Audio-Sample-Rate": {
                    "description": "Output sample rate in Hz (default 24000).",
                    "schema": {"type": "string"},
                },
                "X-Audio-Duration-Seconds": {
                    "description": "Synthesized audio duration in seconds.",
                    "schema": {"type": "string"},
                },
                "X-TTS-First-Audio-Latency-Seconds": {
                    "description": "Time to first synthesized audio chunk.",
                    "schema": {"type": "string"},
                },
                "X-TTS-Processing-Time-Seconds": {
                    "description": "Total Kokoro synthesis duration in seconds.",
                    "schema": {"type": "string"},
                },
                "X-TTS-Model": {
                    "description": "TTS model identifier.",
                    "schema": {"type": "string"},
                },
                "X-TTS-Voice": {
                    "description": "Kokoro voice used.",
                    "schema": {"type": "string"},
                },
            },
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid text, unsupported voice, or invalid speed.",
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "Inference capacity exceeded.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Text-to-Speech model unavailable or failed to initialize.",
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "description": "Text-to-Speech synthesis timed out.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected internal server error.",
        },
    },
)
async def synthesize_speech_endpoint(
    payload: TTSRequest,
    _principal: Principal = Depends(require_scopes("inference:execute")),
    model_manager: ModelManager = Depends(get_model_manager),
) -> Response:
    """Synthesize speech audio for text using Kokoro TTS."""
    try:
        wav_bytes, metrics = await synthesize_speech_wav(
            model_manager,
            text=payload.text,
            voice=payload.voice,
            speed=payload.speed,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except InferenceCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except ModelInitializationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Text-to-Speech synthesis timed out.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during TTS synthesis.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error during speech synthesis.",
        ) from exc

    headers = {
        "X-Audio-Sample-Rate": str(metrics["sample_rate"]),
        "X-Audio-Duration-Seconds": f"{metrics['audio_duration_seconds']:.4f}",
        "X-TTS-First-Audio-Latency-Seconds": f"{metrics['first_audio_latency_seconds']:.4f}",
        "X-TTS-Processing-Time-Seconds": f"{metrics['processing_time_seconds']:.4f}",
        "X-TTS-Model": model_manager.settings.TTS_MODEL,
        "X-TTS-Runtime": model_manager.settings.TTS_RUNTIME,
        "X-TTS-Voice": payload.voice,
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
