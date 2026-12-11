"""Text-to-Speech synthesis service producing in-memory WAV responses."""

from __future__ import annotations

from typing import Any

from backend.services.model_manager import ModelManager
from engine.tts import encode_wav_bytes


def _synthesize_wav_sync(
    model_manager: ModelManager,
    text: str,
    voice: str,
    speed: float,
) -> tuple[bytes, dict[str, Any]]:
    tts = model_manager.get_tts()
    with model_manager.tts_infer_lock:
        audio, metrics = tts.synthesize_pcm(
            text,
            voice=voice,
            speed=speed,
        )
    wav_bytes = encode_wav_bytes(audio, sample_rate=tts.sample_rate)
    return wav_bytes, metrics


async def synthesize_speech_wav(
    model_manager: ModelManager,
    *,
    text: str,
    voice: str,
    speed: float = 1.0,
) -> tuple[bytes, dict[str, Any]]:
    """Synthesize WAV audio off the event loop under bounded concurrency."""
    return await model_manager.run_with_capacity(
        _synthesize_wav_sync,
        model_manager,
        text,
        voice,
        speed,
        timeout=model_manager.settings.TTS_TIMEOUT_SECONDS,
    )
