"""Speech-to-Text REST API endpoint."""

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from backend.core.dependencies import Principal, require_scopes
from backend.schemas.stt import STTResponse
from backend.services.model_manager import (
    InferenceCapacityError,
    ModelInitializationError,
    ModelManager,
    get_model_manager,
)
from backend.services.stt_service import (
    UnsupportedLanguageError,
    UploadTooLargeError,
    read_validated_upload,
    transcribe_wav_bytes,
)
from engine.stt import AudioDurationExceededError, InvalidAudioError

logger = logging.getLogger("voice_ai_platform.routes.stt")

router = APIRouter(tags=["Speech-to-Text"])


@router.post(
    "/stt",
    response_model=STTResponse,
    status_code=status.HTTP_200_OK,
    summary="Transcribe an uploaded WAV audio file",
    description=(
        "Accepts multipart/form-data with a WAV `audio` file (max 10 MB, max 30s) "
        "and an optional `language` code (default `en`). Audio is decoded in memory, "
        "resampled to 16 kHz mono, and transcribed using Faster Whisper Small on CPU."
    ),
    responses={
        413: {"description": "Uploaded audio exceeds maximum permitted size."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid/corrupted WAV audio, duration exceeded, or unsupported language.",
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "Inference capacity exceeded.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Speech-to-Text model unavailable or failed to initialize.",
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "description": "Speech-to-Text inference timed out.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected internal server error.",
        },
    },
)
async def transcribe_audio_endpoint(
    audio: UploadFile = File(
        ...,
        description="WAV audio file (RIFF/WAVE, up to 10 MB and 30 seconds).",
    ),
    language: str | None = Form(
        default="en",
        description="Optional ISO language code (e.g. en, es, fr, de, hi).",
    ),
    vocabulary_hints: str | None = Form(
        default=None,
        description="Optional proper nouns or domain terms (max 240 chars) for Whisper hotword hints.",
    ),
    _principal: Principal = Depends(require_scopes("inference:execute")),
    model_manager: ModelManager = Depends(get_model_manager),
) -> STTResponse:
    """Validate uploaded WAV audio and transcribe it via Faster Whisper."""
    try:
        raw_bytes = await read_validated_upload(
            audio,
            max_bytes=model_manager.settings.MAX_UPLOAD_AUDIO_BYTES,
        )
        result = await transcribe_wav_bytes(
            model_manager,
            raw_bytes,
            language=language,
            vocabulary_hints=vocabulary_hints,
        )
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (
        InvalidAudioError,
        AudioDurationExceededError,
        UnsupportedLanguageError,
        ValueError,
    ) as exc:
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
            detail="Speech-to-Text inference timed out.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during STT transcription.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error during speech recognition.",
        ) from exc

    return STTResponse(**result)
