"""Reusable Faster Whisper Speech-to-Text provider and WAV decoder."""

from __future__ import annotations

import io
import logging
import re
import time
from typing import Any

import ctranslate2
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

logger = logging.getLogger("voice_ai_platform.stt")

_REPEATED_CHAR_RE = re.compile(r"(.)\1{5,}", re.IGNORECASE)
_FILLER_HUM_RE = re.compile(
    r"^(?:h+m+|m+h*|u+h+|u+m+|a+h+|e+r+|e+h+)(?:\s+(?:h+m+|m+h*|u+h+|u+m+|a+h+|e+r+|e+h+))*[.!?, ]*$",
    re.IGNORECASE,
)
_REPEATED_PHRASE_RE = re.compile(
    r"\b([a-z0-9']+(?:\s+[a-z0-9']+){0,2})\b(?:\s+\1\b){3,}",
    re.IGNORECASE,
)


def is_hallucinated_transcript(text: str) -> bool:
    """Return True for degenerate repetitive/hum Whisper hallucinations, preserving short speech."""
    cleaned = text.strip()
    if not cleaned:
        return True
    if _REPEATED_CHAR_RE.search(cleaned):
        return True
    if _FILLER_HUM_RE.match(cleaned):
        return True
    if _REPEATED_PHRASE_RE.search(cleaned):
        return True
    alpha_chars = [ch.lower() for ch in cleaned if ch.isalpha()]
    if len(alpha_chars) >= 6 and len(set(alpha_chars)) <= 2:
        return True
    return False


MAX_VOCABULARY_HINTS_CHARS = 240
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")


def normalize_vocabulary_hints(
    raw: str | None,
    *,
    max_chars: int = MAX_VOCABULARY_HINTS_CHARS,
) -> str | None:
    """Validate and normalize optional proper-noun/domain vocabulary hints."""
    if raw is None:
        return None
    if _CONTROL_CHAR_RE.search(raw):
        cleaned_lines = re.sub(r"[\r\n\t]+", ", ", raw)
        if _CONTROL_CHAR_RE.search(cleaned_lines):
            raise ValueError("vocabulary_hints must not contain control characters.")
        raw = cleaned_lines
    parts = [part.strip() for part in re.split(r"[,\r\n;]+", raw) if part.strip()]
    if not parts:
        return None
    normalized = ", ".join(parts)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if len(normalized) > max_chars:
        raise ValueError(
            f"vocabulary_hints exceeds maximum length of {max_chars} characters."
        )
    return normalized


class InvalidAudioError(ValueError):
    """Raised when uploaded or in-memory audio cannot be decoded."""


class AudioDurationExceededError(ValueError):
    """Raised when decoded audio exceeds the configured maximum duration."""


def _resample_linear(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:
    """Resample 1D float32 audio to target_rate with anti-alias filtering on decimation."""
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)

    signal = audio.astype(np.float32, copy=False)
    if source_rate > target_rate:
        ratio = source_rate / float(target_rate)
        taps = max(1, int(round(ratio)))
        if taps > 1 and signal.size >= taps:
            kernel = np.ones(taps, dtype=np.float32) / float(taps)
            signal = np.convolve(signal, kernel, mode="same").astype(np.float32, copy=False)

    new_length = max(1, int(round(len(signal) * target_rate / source_rate)))
    old_indices = np.linspace(0.0, len(signal) - 1, num=len(signal), dtype=np.float64)
    new_indices = np.linspace(0.0, len(signal) - 1, num=new_length, dtype=np.float64)
    return np.interp(new_indices, old_indices, signal).astype(np.float32)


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
        model_size: str = "base.en",
        device: str = "auto",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        default_language: str = "en",
        beam_size: int = 1,
        num_workers: int = 1,
        local_files_only: bool | None = None,
    ) -> None:
        self.model_size = model_size
        self.cpu_threads = cpu_threads
        self.default_language = default_language
        self.beam_size = max(1, int(beam_size))
        self.num_workers = max(1, int(num_workers))

        req_device = (device or "auto").strip().lower()
        if req_device == "auto":
            try:
                resolved_device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                resolved_device = "cpu"
        else:
            resolved_device = req_device

        resolved_compute = (compute_type or "int8").strip()
        if resolved_device == "cuda" and resolved_compute == "int8":
            resolved_compute = "int8_float16"

        def _load(dev: str, ctype: str) -> WhisperModel:
            threads = 1 if dev == "cuda" else cpu_threads
            if local_files_only is None:
                try:
                    return WhisperModel(
                        model_size,
                        device=dev,
                        compute_type=ctype,
                        cpu_threads=threads,
                        num_workers=self.num_workers,
                        local_files_only=True,
                    )
                except Exception:
                    return WhisperModel(
                        model_size,
                        device=dev,
                        compute_type=ctype,
                        cpu_threads=threads,
                        num_workers=self.num_workers,
                        local_files_only=False,
                    )
            return WhisperModel(
                model_size,
                device=dev,
                compute_type=ctype,
                cpu_threads=threads,
                num_workers=self.num_workers,
                local_files_only=local_files_only,
            )

        try:
            self.model = _load(resolved_device, resolved_compute)
            self.device = resolved_device
            self.compute_type = resolved_compute
        except Exception as exc:
            if resolved_device != "cpu":
                logger.warning(
                    "STT CUDA load failed (%s); falling back to CPU int8.",
                    type(exc).__name__,
                )
                self.device = "cpu"
                self.compute_type = "int8"
                self.model = _load("cpu", "int8")
            else:
                raise

    def warmup(self) -> float:
        """Run a short warm-up inference so CTranslate2 allocates buffers and threads."""
        start = time.perf_counter()
        dummy = np.zeros(8000, dtype=np.float32)
        segments, _ = self.model.transcribe(
            dummy,
            language=self.default_language,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        for _ in segments:
            pass
        return time.perf_counter() - start

    @staticmethod
    def _prepare_waveform(audio: np.ndarray) -> np.ndarray:
        """Ensure contiguous mono float32 waveform with DC removal and quiet-gain normalization."""
        waveform = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).flatten())
        if waveform.size == 0:
            raise InvalidAudioError("Audio input is empty.")
        if not np.all(np.isfinite(waveform)):
            raise InvalidAudioError("Audio input contains non-finite values.")

        mean_val = float(np.mean(waveform))
        if abs(mean_val) > 1e-4:
            waveform = waveform - mean_val

        peak = float(np.max(np.abs(waveform)))
        if 0.005 < peak < 0.25:
            waveform = np.clip(waveform * (0.5 / peak), -1.0, 1.0).astype(np.float32, copy=False)
        elif peak > 1.0:
            waveform = np.clip(waveform / peak, -1.0, 1.0).astype(np.float32, copy=False)

        return waveform

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None = None,
        sample_rate: int = 16000,
        beam_size: int | None = None,
        vocabulary_hints: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe an in-memory float32 NumPy waveform without disk writes."""
        if not isinstance(audio, np.ndarray):
            raise InvalidAudioError("Audio input must be a NumPy array.")

        prep_start = time.perf_counter()
        raw_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        waveform = self._prepare_waveform(audio)
        if sample_rate != 16000:
            waveform = _resample_linear(waveform, sample_rate, 16000)
            sample_rate = 16000
        rms = float(np.sqrt(np.mean(waveform * waveform)))
        peak = float(np.max(np.abs(waveform)))
        preprocess_time = time.perf_counter() - prep_start

        target_language = language.strip() if isinstance(language, str) else None
        if not target_language:
            target_language = self.default_language

        # Fast-path reject dead/ambient microphone silence before running Whisper.
        if raw_peak < 0.0015 and peak < 0.0015 and rms < 0.0004:
            return {
                "text": "",
                "language": target_language,
                "audio_duration_seconds": round(float(len(waveform)) / float(sample_rate), 4),
                "preprocess_time_seconds": round(preprocess_time, 4),
                "infer_time_seconds": 0.0,
                "processing_time_seconds": round(preprocess_time, 4),
                "no_speech_prob": 1.0,
                "avg_logprob": None,
                "compression_ratio": None,
                "rejected_segments": 1,
                "model": self.model_size,
            }

        target_beam_size = (
            max(1, int(beam_size)) if beam_size is not None else self.beam_size
        )
        hotwords = normalize_vocabulary_hints(vocabulary_hints)

        infer_start = time.perf_counter()
        transcribe_kwargs: dict[str, Any] = {
            "language": target_language,
            "beam_size": target_beam_size,
            "temperature": 0.0,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 3,
            "max_new_tokens": 128,
            "vad_filter": False,
            "condition_on_previous_text": False,
        }
        if hotwords:
            transcribe_kwargs["hotwords"] = hotwords
        segments, info = self.model.transcribe(waveform, **transcribe_kwargs)

        accepted_texts: list[str] = []
        no_speech_probs: list[float] = []
        avg_logprobs: list[float] = []
        comp_ratios: list[float] = []
        rejected_segments = 0

        for segment in segments:
            seg_text = segment.text.strip()
            if not seg_text:
                continue
            no_speech = float(getattr(segment, "no_speech_prob", 0.0) or 0.0)
            avg_logprob = float(getattr(segment, "avg_logprob", 0.0) or 0.0)
            comp_ratio = float(getattr(segment, "compression_ratio", 1.0) or 1.0)

            if (
                no_speech >= 0.75
                or (no_speech >= 0.55 and avg_logprob < -0.80)
                or (comp_ratio > 2.4 and avg_logprob < -0.75)
                or is_hallucinated_transcript(seg_text)
            ):
                rejected_segments += 1
                continue

            accepted_texts.append(seg_text)
            no_speech_probs.append(no_speech)
            avg_logprobs.append(avg_logprob)
            comp_ratios.append(comp_ratio)

        infer_time = time.perf_counter() - infer_start
        processing_time = preprocess_time + infer_time
        text = " ".join(accepted_texts).strip()
        if text and is_hallucinated_transcript(text):
            text = ""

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
            "preprocess_time_seconds": round(preprocess_time, 4),
            "infer_time_seconds": round(infer_time, 4),
            "processing_time_seconds": round(processing_time, 4),
            "no_speech_prob": round(max(no_speech_probs), 4) if no_speech_probs else None,
            "avg_logprob": (
                round(sum(avg_logprobs) / len(avg_logprobs), 4) if avg_logprobs else None
            ),
            "compression_ratio": round(max(comp_ratios), 4) if comp_ratios else None,
            "rejected_segments": rejected_segments,
            "model": self.model_size,
        }
