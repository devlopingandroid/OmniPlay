"""Speech-to-Text service layer bridging uploaded WAV audio and STTProvider."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import UploadFile

from backend.services.model_manager import ModelManager
from engine.stt import AudioDurationExceededError, InvalidAudioError, decode_wav_bytes

logger = logging.getLogger("voice_ai_platform.stt_service")

SUPPORTED_STT_LANGUAGES = frozenset({
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "hi",
    "ja",
    "ko",
    "zh",
})


class UploadTooLargeError(ValueError):
    """Raised when uploaded audio exceeds MAX_UPLOAD_AUDIO_BYTES."""


class UnsupportedLanguageError(ValueError):
    """Raised when an unsupported language code is requested."""


def normalize_stt_language(language: str | None) -> str:
    """Validate and normalize requested STT language, defaulting to English."""
    if language is None or not language.strip():
        return "en"
    normalized = language.strip().lower()
    if normalized not in SUPPORTED_STT_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_STT_LANGUAGES))
        raise UnsupportedLanguageError(
            f"Unsupported STT language '{language}'. Supported values: {supported}."
        )
    return normalized


async def read_validated_upload(
    upload: UploadFile,
    *,
    max_bytes: int,
) -> bytes:
    """Read an uploaded audio file in chunks while enforcing size limits."""
    chunks: list[bytes] = []
    total_size = 0
    chunk_size = 64 * 1024

    try:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > max_bytes:
                raise UploadTooLargeError(
                    f"Uploaded audio exceeds maximum permitted size of {max_bytes} bytes."
                )
            chunks.append(chunk)
    finally:
        await upload.close()

    data = b"".join(chunks)
    if not data:
        raise InvalidAudioError("Uploaded audio file is empty.")
    return data


def _transcribe_sync(
    model_manager: ModelManager,
    waveform,
    language: str,
) -> dict[str, Any]:
    stt = model_manager.get_stt()
    with model_manager.stt_infer_lock:
        return stt.transcribe(
            waveform,
            language=language,
            sample_rate=model_manager.settings.AUDIO_SAMPLE_RATE,
        )


async def transcribe_wav_bytes(
    model_manager: ModelManager,
    raw_bytes: bytes,
    *,
    language: str | None = "en",
) -> dict[str, Any]:
    """Decode WAV bytes, validate duration, and run Faster Whisper off event loop."""
    target_language = normalize_stt_language(language)
    waveform, duration_seconds = decode_wav_bytes(
        raw_bytes,
        target_sample_rate=model_manager.settings.AUDIO_SAMPLE_RATE,
        max_duration_seconds=model_manager.settings.MAX_AUDIO_DURATION_SECONDS,
    )

    result = await model_manager.run_with_capacity(
        _transcribe_sync,
        model_manager,
        waveform,
        target_language,
        timeout=model_manager.settings.STT_TIMEOUT_SECONDS,
    )
    result["audio_duration_seconds"] = round(duration_seconds, 4)
    return result
