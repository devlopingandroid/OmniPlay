"""Reusable Faster Whisper Speech-to-Text provider and WAV decoder."""

from __future__ import annotations

import io
import time
from typing import Any

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel


class InvalidAudioError(ValueError):
    """Raised when uploaded or in-memory audio cannot be decoded."""


class AudioDurationExceededError(ValueError):
    """Raised when decoded audio exceeds the configured maximum duration."""


def _resample_linear(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:
    """Resample 1D float32 audio to target_rate using linear interpolation."""
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)

    new_length = max(1, int(round(len(audio) * target_rate / source_rate)))
    old_indices = np.linspace(0.0, len(audio) - 1, num=len(audio), dtype=np.float64)
    new_indices = np.linspace(0.0, len(audio) - 1, num=new_length, dtype=np.float64)
    return np.interp(new_indices, old_indices, audio).astype(np.float32)


def decode_wav_bytes(
    data: bytes,
    *,
    target_sample_rate: int = 16000,
    max_duration_seconds: float = 30.0,
) -> tuple[np.ndarray, float]:
    """Validate WAV header, decode to mono float32, check duration, and resample.

    Returns:
        Tuple of (mono float32 audio at target_sample_rate, original duration in seconds).
    """
    if not data:
        raise InvalidAudioError("Uploaded audio file is empty.")

    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise InvalidAudioError("Unsupported audio format. Expected a valid WAV file.")

    try:
        samples, sample_rate = sf.read(
            io.BytesIO(data),
            dtype="float32",
            always_2d=True,
        )
    except Exception as exc:
        raise InvalidAudioError("Unable to decode WAV audio payload.") from exc

    if sample_rate <= 0 or samples.size == 0 or samples.shape[0] == 0:
        raise InvalidAudioError("Decoded audio contains no samples.")

    duration_seconds = float(samples.shape[0]) / float(sample_rate)
    if duration_seconds > max_duration_seconds:
        raise AudioDurationExceededError(
            f"Audio duration ({duration_seconds:.2f}s) exceeds maximum allowed "
            f"limit of {max_duration_seconds:.2f}s."
        )

    mono = samples.mean(axis=1).astype(np.float32, copy=False)
    if not np.all(np.isfinite(mono)):
        raise InvalidAudioError("Decoded audio contains non-finite values.")

    resampled = _resample_linear(mono, sample_rate, target_sample_rate)
    return resampled, duration_seconds


class STTProvider:
    """Managed Faster Whisper Speech-to-Text provider."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        default_language: str = "en",
        beam_size: int = 3,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.default_language = default_language
        self.beam_size = beam_size

        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None = None,
        sample_rate: int = 16000,
    ) -> dict[str, Any]:
        """Transcribe an in-memory float32 NumPy waveform without disk writes."""
        if not isinstance(audio, np.ndarray):
            raise InvalidAudioError("Audio input must be a NumPy array.")

        waveform = np.asarray(audio, dtype=np.float32).flatten()
        if waveform.size == 0:
            raise InvalidAudioError("Audio input is empty.")
        if not np.all(np.isfinite(waveform)):
            raise InvalidAudioError("Audio input contains non-finite values.")

        target_language = language.strip() if isinstance(language, str) else None
        if not target_language:
            target_language = self.default_language

        start = time.perf_counter()
        segments, info = self.model.transcribe(
            waveform,
            language=target_language,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        processing_time = time.perf_counter() - start

        measured_duration = getattr(info, "duration", None)
        audio_duration = (
            float(measured_duration)
            if isinstance(measured_duration, (int, float)) and measured_duration > 0
            else float(len(waveform)) / float(sample_rate)
        )
        detected_language = getattr(info, "language", None) or target_language

        return {
            "text": text,
            "language": detected_language,
            "audio_duration_seconds": round(audio_duration, 4),
            "processing_time_seconds": round(processing_time, 4),
            "model": self.model_size,
        }
