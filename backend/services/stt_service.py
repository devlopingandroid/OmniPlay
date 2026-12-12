"""Speech-to-Text service layer bridging uploaded WAV audio and STTProvider."""

from __future__ import annotations

import inspect
import logging
from typing import Any

from fastapi import UploadFile

from backend.core.profiles import validate_stt_language_compatibility
from backend.services.model_manager import ModelManager
from engine.stt import InvalidAudioError, decode_wav_bytes, normalize_vocabulary_hints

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


def call_stt_transcribe(
    stt: Any,
    waveform: Any,
    *,
    language: str,
    sample_rate: int,
    beam_size: int | None = None,
    vocabulary_hints: str | None = None,
) -> dict[str, Any]:
    """Invoke STT.transcribe passing optional beam_size/vocabulary_hints when supported."""
    try:
        sig = inspect.signature(stt.transcribe)
        params = sig.parameters
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        params = {}
        accepts_kwargs = False

    kwargs: dict[str, Any] = {
        "language": language,
        "sample_rate": sample_rate,
    }
    if beam_size is not None and (accepts_kwargs or "beam_size" in params):
        kwargs["beam_size"] = beam_size
    if vocabulary_hints is not None and (
        accepts_kwargs or "vocabulary_hints" in params
    ):
        kwargs["vocabulary_hints"] = vocabulary_hints
    return stt.transcribe(waveform, **kwargs)


def _transcribe_sync(
    model_manager: ModelManager,
    waveform,
    language: str,
    vocabulary_hints: str | None = None,
) -> dict[str, Any]:
    stt = model_manager.get_stt(model_size=model_manager.settings.STT_MODEL)
    with model_manager.stt_infer_lock:
        return call_stt_transcribe(
            stt,
            waveform,
            language=language,
            sample_rate=model_manager.settings.AUDIO_SAMPLE_RATE,
            beam_size=model_manager.settings.STT_BEAM_SIZE,
            vocabulary_hints=vocabulary_hints,
        )


async def transcribe_wav_bytes(
    model_manager: ModelManager,
    raw_bytes: bytes,
    *,
    language: str | None = "en",
    vocabulary_hints: str | None = None,
) -> dict[str, Any]:
    """Decode WAV bytes, validate duration/language/vocab, and run Faster Whisper off event loop."""
    target_language = normalize_stt_language(language)
    try:
        validate_stt_language_compatibility(
            model_manager.settings.STT_MODEL,
            target_language,
        )
    except ValueError as exc:
        raise UnsupportedLanguageError(str(exc)) from exc

    normalized_hints = normalize_vocabulary_hints(
        vocabulary_hints,
        max_chars=model_manager.settings.STT_MAX_VOCABULARY_CHARS,
    )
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
        normalized_hints,
        timeout=model_manager.settings.STT_TIMEOUT_SECONDS,
    )
    result["audio_duration_seconds"] = round(duration_seconds, 4)
    return result
